import numpy as np

import torch
import wandb
import yaml
import os
import sys
import copy
import hashlib
import json
import logging
import random
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tqdm.auto import tqdm

from alfa_d.encoders import ENCODERS
from alfa_d.data import TrajBuffer, StepBuffer
from alfa_d.overrides import apply_overrides, deep_merge, load_overlay

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"
torch.set_default_dtype(torch.float32)

ENCODER_OVERRIDES_DIR = Path("configs/config_overrides/encoder")
ALGORITHM_OVERRIDES_DIR = Path("configs/config_overrides/algorithm")

logger = logging.getLogger("alfa_d")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_checkpoint_variant(variants):
    """Variant whose score drives best-checkpoint selection: the smallest jitter-scale
    variant (named "..._s<scale>" by apply_eval_variants/jitter_sweep.py) if one is
    configured, else Demo, else the eval set's only/first variant. Demo alone is binary
    after the first-solve fix (single canonical layout, deterministic eval) and can't
    discriminate between checkpoints."""
    scaled = []
    for v in variants:
        match = re.search(r"_s([0-9]*\.?[0-9]+)$", v)
        if match:
            scaled.append((float(match.group(1)), v))
    if scaled:
        return min(scaled)[1]
    if "Demo" in variants:
        return "Demo"
    return variants[0]


class BaseAgent:
    """
    BaseAgent provides shared functionality for D4RL, Gym, and Miracle agents.
    Subclasses should implement environment-specific logic.
    """
    def __init__(self, seed: int = 0, use_wandb: bool = False, data_collector: bool = False,
                 benchmark_protocol_override=None, show_progress: bool = False, **env_kwargs):
        self.seed = seed
        set_seed(seed)
        self.use_wandb = use_wandb
        self.data_collector = data_collector
        self.show_progress = show_progress
        self._interaction_progress = None
        # deterministic eval + best-checkpoint selection (sim2real transfer):
        self.deterministic_eval = False        # runner sets True to use the policy mean at eval
        self._eval_deterministic = False        # active only during evaluate()
        self.best_eval_score = float("-inf")
        self.best_checkpoint_path = None         # runner sets '<path>.best.pt' to enable
        self.selection_variant = None
        self._best_selection = None
        # Run identity (real-world protocol integrity): the runner may set run_tag
        # to separate a zero-shot pass, a fine-tune, a from-scratch reference, and a
        # curriculum stage at the same seed, which otherwise collide on one path.
        self.run_tag = None
        self.run_start_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self.benchmark_protocol_override = benchmark_protocol_override or {}
        self.env = self._create_env(**env_kwargs)
        # Fixed eval layouts, offset by run seed: paired across algorithms, varied across seeds.
        if hasattr(self.env, "eval_seed_base"):
            self.env.eval_seed_base = 1_000_000 + 10_000 * int(seed)
        self.obs_dim = self.env.state_dim
        self.action_type = self.env.action_type
        self.action_dim = self.env.action_dim
        self.task_emb_dim = self.env.task_emb_dim
        self.robot_emb_dim = self.env.robot_emb_dim
        self.qpos_dim = self.env.qpos_dim
        self.qvel_dim = self.env.qvel_dim
        self.scope_keys = self._resolve_scope_keys()
        self._create_encoders()
        self._get_benchmark_protocol()
        self._init_results_structure()
        if not self.data_collector:
            self.dataset = self.env.create_dataset()
            self.offline_buffer, self.offline_step_buffer = self.env.create_offline_buffer()
        self.online_buffer = TrajBuffer()
        self.online_step_buffer = StepBuffer()
        self.evaluation_counter = 0
        # reset options for TRAINING resets (None -> the env's default clean layout).
        # Set to a {task_name, robot_type, variant_config} dict to train under a
        # variant (e.g. object-noise TestJitter) -- see scripts/run_sim_proxy.py.
        self.train_options = None
        # Multi-cell MIRACLE runs (multi_task/multi_embodiment/full) train one
        # (task, robot) cell per collection round, as a real-robot campaign would: tasks
        # differ in entity count and episode length, so the online buffer (reset every
        # round) and the demo buffer in use must share one task. Cells are visited in a
        # seeded shuffled cycle; single-cell runs never enter this path.
        self._cells = [(task, robot) for task in getattr(self.env, "tasks", [])
                       for robot in getattr(self.env, "robots", [])]
        self._cell_rng = np.random.RandomState(seed)
        self._cell_queue = []
        # runner-set {task: int}: a task's cells appear that many times per cycle, so
        # a shared run can give each pair its single-regime share of the budget.
        # None keeps the uniform cycle (identical schedule to runs without it).
        self.cell_weights = None
        self.cell_steps = {}         # "task/robot" -> environment steps collected
        self._round_options = None
        self.offline_buffers = None
        if len(self._cells) > 1 and not self.data_collector:
            self.offline_buffers = self.env.create_offline_buffers_by_task()
        # runner-set: write '<snapshot_dir>/step<N>.pt' at every eval point, and flush
        # the result curves at every eval so a time-limit kill keeps the curve so far.
        self.snapshot_dir = None
        self.flush_results_on_eval = False
        # runner-set: full training state rewritten at every eval point, for chained
        # 24 h segments (resume_training_state); wandb_run_id resumes the same run.
        self.resume_state_path = None
        self.wandb_run_id = None
        self._git_commit_cache = None
        # (progress in [0,1]) -> jitter_scale, applied to TRAINING resets only. Sampled per
        # reset, not switched in stages, so scale~0 (where the demos live) stays in the mix.
        self.jitter_curriculum = None
        self.obs, self.infos = self.env.reset()
        self.old_obs = self.obs.copy()

    def register_algorithm(self, algorithm: str):
        self.algorithm = algorithm
        self.algorithm_name = algorithm.__class__.__name__
        self.algorithm.action_dim = self.action_dim
        self.algorithm.obs_dim = self.obs_dim
        self.algorithm.task_emb_dim = self.task_emb_dim
        self.algorithm.robot_emb_dim = self.robot_emb_dim
        self.algorithm.state_dim = self.encoder.state_dim
        self.algorithm_overrides, self.algorithm_override_files = load_overlay(
            ALGORITHM_OVERRIDES_DIR, self.scope_keys, name=self.algorithm_name.lower(),
        )
        # Per-run settings from run_job.py --algorithm_set, applied last.
        cli_overrides = getattr(self, "cli_algorithm_overrides", None)
        if cli_overrides:
            self.algorithm_overrides = deep_merge(self.algorithm_overrides, cli_overrides)
            self.algorithm_override_files = list(self.algorithm_override_files) + ["--algorithm_set"]
        group_name = f"{self.algorithm_name}_{self.encoder_abbr}"
        if len(self.env.tasks) == 1:
            group_name = f"{self.env.tasks[0]}_" + group_name
        # initialize the wandb logger
        tags = [self.env.robots[0]]
        extra_tags = os.environ.get("WANDB_TAGS", "")
        tags.extend(t.strip() for t in extra_tags.split(",") if t.strip())
        wandb.init(
            project=f"benchmark-{self.type}",
            name=group_name+f"_{self.seed}",
            group=group_name,
            mode = "online" if self.use_wandb else "disabled",
            tags=tags,
            id=self.wandb_run_id,
            resume="allow" if self.wandb_run_id else None,
        )
        # Define custom metrics with custom step
        wandb.define_metric("benchmark/*", step_metric="interaction_steps")
        wandb.define_metric("video/*", step_metric="interaction_steps")

    def _create_env(self, **kwargs) -> None:
        """
        Create the environment. This method should be overridden by subclasses.
        """
        raise NotImplementedError("Subclasses should implement this method.")

    def _resolve_scope_keys(self):
        """Build override scope progressively (broadest -> narrowest).

        Encoder/algorithm override files are keyed by suite then by mode-aware
        scope: gym/d4rl pair with their single env; MIRACLE adds robot and
        task when those dimensions are fixed for the run.
        """
        suite = self.type
        if suite != "miracle":
            return [suite, self.env.tasks[0]]
        keys = [suite, self.mode]
        if self.mode == "single":
            keys += [self.env.robots[0], self.env.tasks[0]]
        elif self.mode == "multi_task":
            keys.append(self.env.robots[0])
        elif self.mode == "multi_embodiment":
            keys.append(self.env.tasks[0])
        return keys

    def _create_encoders(self) -> None:
        """
        Create the encoder. The default is the identity encoder.
        """
        self.encoder, encoder_config, self.encoder_override_files, self.encoder_overrides = \
            self.build_encoder(self.encoder_type)
        self.encoder_abbr = encoder_config.get("abbreviation", "")

    def build_encoder(self, encoder_type):
        """A fresh encoder of `encoder_type` with this run's scoped overrides.
        Returns (encoder, config, override_files, overrides)."""
        with open(f"configs/encoder/{encoder_type}.yaml", 'r', encoding='utf-8') as f:
            encoder_config = yaml.safe_load(f)
        encoder_config, override_files, overrides = apply_overrides(
            encoder_config, ENCODER_OVERRIDES_DIR, self.scope_keys, name=encoder_type,
        )
        encoder = ENCODERS[encoder_type](
            self.obs_dim,
            self.task_emb_dim,
            self.robot_emb_dim,
            self.qpos_dim,
            self.qvel_dim,
            self.env.frame_stack,
            encoder_config
        ).to(device)
        return encoder, encoder_config, override_files, overrides

    def _get_benchmark_protocol(self) -> None:
        with open("configs/benchmark/env_protocol.yaml", 'r', encoding='utf-8') as f:
            benchmark_protocol = yaml.safe_load(f)[self.type]
        self.interaction_steps = 0
        self.interaction_budget = benchmark_protocol["interaction_budget"]['default']
        if len(self.env.tasks) == 1:
            task_multiplier = benchmark_protocol["interaction_budget"]['tasks_multipliers'][self.env.tasks[0]]
            self.interaction_budget *= task_multiplier
        mode_multiplier = benchmark_protocol["interaction_budget"]['mode_multipliers'][self.mode]
        self.interaction_budget *= mode_multiplier
        # Curve points are fixed by num_eval_points; spacing scales with the
        # budget (eval_interval = budget / num_eval_points, floored). Falls back
        # to the static eval_interval when num_eval_points is unset.
        num_eval_points = benchmark_protocol.get("num_eval_points")
        if num_eval_points and self.interaction_budget:
            floor = benchmark_protocol.get("min_eval_interval", 1)
            self.eval_interval = max(floor, int(self.interaction_budget // num_eval_points))
        else:
            self.eval_interval = benchmark_protocol["eval_interval"]
        self.num_evaluations = benchmark_protocol["num_evaluations"]
        self.eval_variant = benchmark_protocol["eval_variant"]
        for key in ("interaction_budget", "eval_interval", "num_evaluations", "eval_variant"):
            if key in self.benchmark_protocol_override:
                setattr(self, key, self.benchmark_protocol_override[key])
        # eval_variant is fixed for the whole run, so the checkpoint-selection variant
        # can be resolved once here instead of re-derived on every evaluate() call.
        self.checkpoint_score_variant = select_checkpoint_variant(self.eval_variant)

    def _init_results_structure(self) -> None:
        tasks = self.env.tasks
        robots = self.env.robots
        variants = self.eval_variant
        self.results = {}
        for robot in robots:
            self.results[robot] = {}
            for task in tasks:
                self.results[robot][task] = {}
                for variant in variants:
                    self.results[robot][task][variant] = {"steps": [], "scores": []}

    def _reset_options(self):
        """Training reset options, with the jitter curriculum applied if one is set."""
        if self._round_options is not None and not self.train_options:
            return self._round_options
        if self.jitter_curriculum is None or not self.train_options:
            return self.train_options
        progress = min(1.0, self.interaction_steps / max(1, self.interaction_budget))
        options = dict(self.train_options)
        variant_config = dict(options.get("variant_config") or {})
        variant_config["jitter_scale"] = float(self.jitter_curriculum(progress))
        options["variant_config"] = variant_config
        return options

    def _next_cell(self):
        """Advance a multi-cell run to the next (task, robot) of its shuffled cycle."""
        if not self._cell_queue:
            cells = self._cells
            if self.cell_weights:
                cells = [cell for cell in cells for _ in range(int(self.cell_weights.get(cell[0], 1)))]
            self._cell_queue = [cells[i] for i in self._cell_rng.permutation(len(cells))]
        task, robot = self._cell_queue.pop(0)
        # variant_config {} is exactly the options=None path's nominal layout
        # (miracle_gym.reset -> set_variant({})).
        self._round_options = {"task_name": task, "robot_type": robot, "variant_config": {}}
        self.offline_buffer, self.offline_step_buffer = self.offline_buffers[task]

    def demo_buffers(self):
        """Demo buffers whose batches never mix entity counts: one per task in a
        multi-cell run, else the single offline buffer."""
        if self.offline_buffers is None:
            return [self.offline_buffer]
        return [trajectory_buffer for trajectory_buffer, _ in self.offline_buffers.values()]

    def __call__(self, obs, info):
        return self.predict_action(obs, info)

    def predict_action(self, obs, info=None, *args, return_info=False, **kwargs):
        """Seam the interaction loop routes through, so a suite can adapt the
        algorithm's output without patching the algorithm object."""
        # deterministic (policy-mean) actions during evaluate(); only injected when
        # active so algorithms that don't support the kwarg are untouched in training.
        if self._eval_deterministic:
            kwargs.setdefault("deterministic", True)
        return self.algorithm.predict_action(
            obs, info, *args, return_info=return_info, **kwargs)

    def _update_interaction_progress(self):
        """Update the optional run-wide interaction-step progress bar."""
        if not self.show_progress:
            return
        if self._interaction_progress is None:
            self._interaction_progress = tqdm(
                total=self.interaction_budget,
                initial=0,
                desc="Interaction steps",
                unit="step",
                dynamic_ncols=True,
            )
        delta = self.interaction_steps - self._interaction_progress.n
        if delta > 0:
            self._interaction_progress.update(delta)
    
    def interact(self, num_steps=None, num_episodes = None, random_ratio = 0.0, reset_buffer=True) -> tuple:
        """Interact with the environment for a given number of steps."""
        self.algorithm.eval()
        num_episodes = 1000000 if num_episodes is None else num_episodes
        num_steps = 1000000 if num_steps is None else num_steps
        steps, episodes = 0, 0
        if self.offline_buffers is not None:
            self._next_cell()
        if reset_buffer:
            self.online_buffer.reset()
        while episodes < num_episodes and steps < num_steps:
            obs, infos = self.env.reset(options=self._reset_options())
            old_obs = obs.copy()
            dones = [False] * self.env.num_envs
            episode_steps = 0
            t = 0
            while not all(dones) and steps < num_steps:
                if random_ratio > 0.0 and np.random.rand() < random_ratio:
                    actions = self.env.sample_action()
                    # Keyword, not positional: positionally it binds to `return_info` for the
                    # many signatures lacking `actions`, giving a misleading TypeError.
                    _, prediction_info = self.predict_action(obs, infos, actions=actions, return_info=True)
                else:
                    actions, prediction_info = self.predict_action(obs, infos, return_info=True)
                obs, rewards, terminateds, truncateds, infos= self.env.step(actions)
                dones = terminateds | truncateds
                progress = torch.ones((self.env.num_envs,), device=device) * (t + 1)
                # A step the env flagged invalid (a real-world fault) must not
                # become PPO data; sim suites never set the flag.
                if not (isinstance(infos, dict) and infos.get("valid") is False):
                    self.online_buffer.add_step(
                        **old_obs,
                        actions=actions,
                        rewards=rewards,
                        next_observation=obs['observation'],
                        dones=dones,
                        # progress=progress,
                        **self._next_proprio(obs),
                        **prediction_info
                    )
                old_obs = obs.copy()
                steps += self.env.num_envs
                episode_steps += self.env.num_envs
                self.interaction_steps += self.env.num_envs
                self._update_interaction_progress()
                t += 1
            if any(dones):
                # Consume the pending NEXT_STEP autoreset (as rollout() does): gymnasium
                # 1.1.1's async worker only clears it on reset() with shared_memory, so the
                # next episode's first step would otherwise be an ignored action resetting
                # with options=None (dropping train_options / the round's cell). Unrecorded
                # and uncounted.
                self.env.step(actions)
            episodes += self.env.num_envs
            self.online_buffer.finalize_trajectory()
            if self.interaction_steps >= self.interaction_budget:
                self.evaluate()
                break
            if (self.interaction_steps % self.eval_interval) < episode_steps:
                self.evaluate()
        if self.offline_buffers is not None:
            cell = f"{self._round_options['task_name']}/{self._round_options['robot_type']}"
            self.cell_steps[cell] = self.cell_steps.get(cell, 0) + steps

    def _next_proprio(self, obs):
        """Next-step proprioception for algorithms that bootstrap from it
        (`stores_next_proprio`); empty otherwise, so the buffer is unchanged."""
        if not getattr(self.algorithm, "stores_next_proprio", False) or "qpos" not in obs:
            return {}
        return {"next_qpos": obs["qpos"], "next_qvel": obs["qvel"]}

    def step_env(self):
        self.algorithm.eval()
        actions, prediction_info = self.predict_action(self.obs, self.infos, return_info=True)
        self.obs, rewards, terminateds, truncateds, self.infos= self.env.step(actions)
        dones = terminateds | truncateds
        self.online_step_buffer.add_step(
            **self.old_obs,
            actions=actions,
            rewards=rewards,
            next_observation=self.obs['observation'],
            dones=dones,
            **self._next_proprio(self.obs),
            **prediction_info
        )
        self.old_obs = self.obs.copy()
        self.interaction_steps += self.env.num_envs
        self._update_interaction_progress()
        if self.interaction_steps >= self.interaction_budget:
            self.evaluate() 
        if (self.interaction_steps % self.eval_interval) == 0:
            self.evaluate()
        if all(dones):
            self.obs, self.infos = self.env.reset(options=self._reset_options())
            self.old_obs = self.obs.copy()

    def evaluate(self):
        self.algorithm.eval()
        self._eval_deterministic = self.deterministic_eval
        # Real-world envs additionally return per-trial records (achieved reset
        # state, score trace, faults) -- opt-in via env.record_trials so sim
        # suites (whose env.evaluate() takes no return_trials kwarg) are untouched.
        record_trials = getattr(self.env, "record_trials", False)
        try:
            if record_trials:
                results, trial_records = self.env.evaluate(
                    self, self.num_evaluations, variants=self.eval_variant, return_trials=True)
            else:
                results = self.env.evaluate(self, self.num_evaluations, variants=self.eval_variant)
                trial_records = None
        finally:
            self._eval_deterministic = False
        if trial_records:
            self._append_trial_records(trial_records)
        # Store scores over steps in the pre-initialized structure
        score_sum = 0.0
        score_count = 0
        for robot in results.keys():
            for task in results[robot].keys():
                for variant in results[robot][task].keys():
                    score = results[robot][task][variant]
                    self.results[robot][task][variant]["steps"].append(self.interaction_steps)
                    self.results[robot][task][variant]["scores"].append(score)
                    # avg_score drives best-checkpoint selection -- use only the
                    # variant resolved once in _get_benchmark_protocol.
                    if variant == self.checkpoint_score_variant:
                        score_sum += float(score)
                        score_count += 1
        # Log results to wandb
        results_log = {"interaction_steps": self.interaction_steps}
        for robot in results.keys():
            for task in results[robot].keys():
                for variant in results[robot][task].keys():
                    results_log[f"benchmark/{robot}_{task}_{variant}"] = results[robot][task][variant]
        # Hardware only: faults are excluded from the success mean, so report the rate separately.
        for robot, tasks in getattr(self.env, "fault_stats", {}).items():
            for task, variants in tasks.items():
                for variant, stats in variants.items():
                    prefix = f"faults/{robot}_{task}_{variant}"
                    results_log[f"{prefix}_rate"] = stats["fault_rate"]
                    results_log[f"{prefix}_n_scored"] = stats["n_scored"]
        # if self.evaluation_counter % 5 == 0:
        #     video_paths = self.env.record_videos(self,
        #                                          save_dir=f"videos/{self.type}/{self.mode}/",
        #                                          label=f"{self.algorithm_name}_{self.interaction_steps}",
        #                                          variants=self.eval_variant)
        #     for variant, video in zip(self.eval_variant, video_paths):
        #         results_log[f"video/{variant}"] = wandb.Video(video, caption=f"{self.algorithm_name} {variant} interaction step {self.interaction_steps}")
        wandb.log(results_log)
        self.evaluation_counter += 1
        if self.snapshot_dir:
            # tmp + rename: a time-limit kill mid-write must not leave a truncated
            # step<N>.pt for the offline evaluation to load.
            snapshot = os.path.join(self.snapshot_dir, f"step{self.interaction_steps:010d}.pt")
            os.replace(self.save_policy(snapshot + ".tmp"), snapshot)
        if self.flush_results_on_eval:
            self.save_results(verbose=False)
        if self.resume_state_path:
            self.save_training_state(self.resume_state_path)
        avg_score = score_sum / score_count if score_count else float("nan")
        # Selection score: one named variant if the runner asked for it, else the mean.
        selection_score, selection_count = avg_score, score_count
        if self.selection_variant:
            picked = [results[rb][tk][self.selection_variant]
                      for rb in results for tk in results[rb]
                      if self.selection_variant in results[rb][tk]]
            if picked:
                selection_score, selection_count = sum(picked) / len(picked), len(picked)
        logger.info(
            f"[eval {self.evaluation_counter}] "
            f"steps={self.interaction_steps}/{self.interaction_budget} "
            f"avg_score={avg_score:.4f}"
        )
        # best-checkpoint selection: save the highest-eval policy (not just the final,
        # which may have collapsed). Enabled when the runner sets best_checkpoint_path.
        if self.best_checkpoint_path and selection_count and selection_score >= self.best_eval_score:
            self.best_eval_score = selection_score
            # float(): the per-variant path reads numpy scalars out of the results dict,
            # and a numpy scalar in the payload makes torch.load reject the checkpoint
            # under PyTorch>=2.6's weights_only=True default.
            self._best_selection = {"score": float(selection_score), "step": int(self.interaction_steps),
                                    "deterministic": bool(self.deterministic_eval),
                                    "variant": self.selection_variant or "mean"}
            self.save_policy(self.best_checkpoint_path)

    def _git_commit(self):
        # Cached: HEAD is fixed for the process and results are now flushed per eval.
        if self._git_commit_cache is None:
            try:
                self._git_commit_cache = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
            except Exception:
                return None
        return self._git_commit_cache

    def _config_hash(self):
        payload = {
            "algorithm_overrides": getattr(self, "algorithm_overrides", None),
            "encoder_overrides": getattr(self, "encoder_overrides", None),
        }
        blob = json.dumps(self._metadata_value(payload), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def _result_dir(self, robot, task, variant):
        """Result directory for (robot, task, variant), namespaced by run_tag
        when set so a zero-shot pass, a fine-tune, a from-scratch reference, and
        a curriculum stage at the same seed never overwrite each other."""
        directory = (f"benchmark_results/{self.type}/{self.mode}/{robot}/{task}/"
                     f"{variant}/{self.algorithm_name}/{self.encoder_type}")
        if self.run_tag:
            directory = f"{directory}/{self.run_tag}"
        return directory

    def _append_trial_records(self, trial_records):
        """Write per-trial records (achieved reset state, score trace, faults)
        alongside the aggregate curve, so paired/hierarchical statistics and
        failure-category breakdowns survive past the per-point mean."""
        replace_existing = bool(getattr(self, "replace_existing_trial_records", False))
        for robot, by_task in trial_records.items():
            for task, by_variant in by_task.items():
                for variant, trials in by_variant.items():
                    if not trials:
                        continue
                    directory = self._result_dir(robot, task, variant)
                    os.makedirs(directory, exist_ok=True)
                    path = f"{directory}/{self.seed}.trials.jsonl"
                    with open(path, "w" if replace_existing else "a") as f:
                        for trial in trials:
                            record = self._metadata_value({
                                **trial,
                                "interaction_steps": self.interaction_steps,
                                "algorithm": self.algorithm_name,
                                "seed": self.seed,
                                "run_tag": self.run_tag,
                            })
                            f.write(json.dumps(record) + "\n")
        if replace_existing:
            # Eval-only runs evaluate once. Reset defensively so a later call in
            # the same process cannot erase the records written above.
            self.replace_existing_trial_records = False

    def _metadata_value(self, value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {str(key): self._metadata_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._metadata_value(item) for item in value]
        return value

    def _write_metadata_sidecar(self, filename, robot, task, variant):
        run_metadata = getattr(self, "run_metadata", {})
        metadata = run_metadata.copy() if isinstance(run_metadata, dict) else {}
        metadata.update({
            "type": self.type,
            "suite": metadata.get("suite", self.type),
            "stage": metadata.get("stage"),
            "run_tag": self.run_tag,
            "mode": self.mode,
            "robot": robot,
            "task": task,
            "variant": variant,
            "env_name": metadata.get("env_name", getattr(self.env, "env_name", task)),
            "algorithm": getattr(self, "algorithm_name", metadata.get("algorithm")),
            "encoder": self.encoder_type,
            "seed": self.seed,
            "reward_mode": metadata.get("reward_mode"),
            "dense_reward": metadata.get("dense_reward"),
            "interaction_budget": self.interaction_budget,
            "eval_interval": self.eval_interval,
            "num_evaluations": self.num_evaluations,
            "eval_variant": self.eval_variant,
            "run_start_utc": self.run_start_utc,
            "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "git_commit": self._git_commit(),
            "config_hash": self._config_hash(),
        })
        if getattr(self, "encoder_override_files", None):
            metadata["encoder_override_files"] = self.encoder_override_files
            metadata["encoder_overrides"] = self.encoder_overrides
        if getattr(self, "algorithm_override_files", None):
            metadata["algorithm_override_files"] = self.algorithm_override_files
            metadata["algorithm_overrides"] = self.algorithm_overrides
        metadata["scope_keys"] = self.scope_keys
        if self.cell_steps:
            metadata["cell_weights"] = self.cell_weights
            metadata["cell_steps"] = self.cell_steps
        metadata_filename = os.path.splitext(filename)[0] + ".metadata.json"
        with open(metadata_filename, "w") as f:
            json.dump(self._metadata_value(metadata), f, indent=2, sort_keys=True)
            f.write("\n")
                
    def save_policy(self, path):
        """Serialize the trained policy so it can be reloaded for evaluation-only.

        alfa_d normally keeps policies in memory for the lifetime of a run; this
        additive hook lets evaluation-only studies (e.g. the FixColour
        compositional diagnostics) reuse a trained FixColour policy without
        retraining. The encoder is owned by the agent and may not be a submodule
        of the algorithm, so both state dicts are saved. No algorithm code or
        hyperparameters are touched.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        run_metadata = self._metadata_value(getattr(self, "run_metadata", {}))
        sim_metadata = run_metadata.get("sim_proxy", {}) if isinstance(run_metadata, dict) else {}
        contract = (run_metadata.get("contract") if isinstance(run_metadata, dict) else None) \
            or sim_metadata.get("contract")
        payload = {
            "algorithm_state": self.algorithm.state_dict(),
            "encoder_state": self.encoder.state_dict(),
            "algorithm_name": getattr(self, "algorithm_name", None),
            "encoder_type": self.encoder_type,
            "action_dim": self.action_dim,
            "contract": contract,
            "scope_keys": self.scope_keys,
            "seed": self.seed,
            "interaction_steps": self.interaction_steps,
            "git_commit": self._git_commit(),
            "run_metadata": run_metadata,
            "selection": getattr(self, "_best_selection", None),  # {score, step} for *.best.pt
        }
        torch.save(payload, path)
        logger.info(f"Saved policy checkpoint to {path}")
        return path

    def save_training_state(self, path):
        """Everything needed to continue this run in a new job: weights, the
        algorithm's optimizer/scheduler state and counters, training progress and
        curves, the multi-cell schedule, and the process RNGs. Written atomically.
        Not bit-exact on resume: env-worker RNGs and the partial collection round
        since the last update are not kept (the round restarts)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "algorithm_state": self.algorithm.state_dict(),
            "encoder_state": self.encoder.state_dict(),
            "algorithm_training_state": self.algorithm.training_state(),
            "agent_state": {
                "interaction_steps": self.interaction_steps,
                "evaluation_counter": self.evaluation_counter,
                "best_eval_score": self.best_eval_score,
                "_best_selection": self._best_selection,
                "results": self.results,
                "_cell_queue": self._cell_queue,
                "cell_steps": self.cell_steps,
            },
            "rng_state": {
                "numpy": np.random.get_state(),
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "cells": self._cell_rng.get_state(),
            },
            "wandb_run_id": getattr(wandb.run, "id", None),
            "git_commit": self._git_commit(),
        }
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)
        return path

    def resume_training_state(self, path):
        """Restore a state written by save_training_state into this freshly built
        agent + algorithm; the algorithm's run() loop then continues from the next
        collection round."""
        payload = torch.load(path, map_location=device, weights_only=False)
        self.algorithm.load_state_dict(payload["algorithm_state"])
        self.encoder.load_state_dict(payload["encoder_state"])
        self.algorithm.load_training_state(payload["algorithm_training_state"])
        for name, value in payload["agent_state"].items():
            setattr(self, name, value)
        rng = payload["rng_state"]
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        # map_location moved these ByteTensors to the device; RNG setters need CPU.
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        self._cell_rng.set_state(rng["cells"])
        # One-off offline pre-training (LAPO) is already in the restored weights.
        self.algorithm.skip_pretrain = True
        if self.snapshot_dir and os.path.isdir(self.snapshot_dir):
            # Snapshots the killed segment wrote after this state belong to a branch
            # that is being re-run; drop them so the curve has one value per step.
            for name in os.listdir(self.snapshot_dir):
                if name.startswith("step") and name.endswith(".pt") \
                        and int(name[len("step"):-len(".pt")]) > self.interaction_steps:
                    os.remove(os.path.join(self.snapshot_dir, name))
        logger.info(f"Resumed training state from {path} at step {self.interaction_steps}")
        return payload

    def load_policy(self, path, strict=True):
        """Reload a policy saved by ``save_policy`` into this agent in place.

        The agent must be constructed with the same suite/mode/robot/task/
        algorithm/encoder/seed so architectures match. Used by the FixColour
        diagnostic runner to evaluate a trained policy without retraining.
        """
        # weights_only=False: these are our own checkpoints and the payload carries
        # provenance (run metadata, selection record) alongside the tensors, which the
        # weights_only unpickler refuses. Loading is already gated on the file coming
        # from our own run tree.
        payload = torch.load(path, map_location=device, weights_only=False)
        self.algorithm.load_state_dict(payload["algorithm_state"], strict=strict)
        self.encoder.load_state_dict(payload["encoder_state"], strict=strict)
        self.interaction_steps = payload.get("interaction_steps", self.interaction_steps)
        logger.info(f"Loaded policy checkpoint from {path}")
        return payload

    def close(self):
        """Clean up resources and save results to numpy arrays."""
        if self._interaction_progress is not None:
            self._interaction_progress.close()
            self._interaction_progress = None
        self.save_results()
        self.env.close()
        wandb.finish()

    def save_results(self, verbose=True):
        """Write every (robot, task, variant) curve and its metadata sidecar."""
        for robot in self.results.keys():
            for task in self.results[robot].keys():
                for variant in self.results[robot][task].keys():
                    # Create a 2D numpy array with steps and scores
                    steps = np.array(self.results[robot][task][variant]["steps"])
                    scores = np.array(self.results[robot][task][variant]["scores"])
                    result_data = np.column_stack((steps, scores))
                    # Save to numpy file with appropriate filename (run_tag-namespaced
                    # when set, so a zero-shot pass, a fine-tune, a from-scratch
                    # reference, and a curriculum stage never collide at one seed).
                    directory = self._result_dir(robot, task, variant)
                    os.makedirs(directory, exist_ok=True)
                    filename = f"{directory}/{self.seed}.npy"
                    np.save(filename, result_data)
                    self._write_metadata_sidecar(filename, robot, task, variant)
                    if verbose:
                        print(f"Saved results to {filename}")

    
