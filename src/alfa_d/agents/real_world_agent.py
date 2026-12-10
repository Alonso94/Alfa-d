import numpy as np
import torch
from pathlib import Path

from .base import BaseAgent
from alfa_d.envs.real_world_env import RealWorldEnv

class RealWorldAgent(BaseAgent):
    """Real-world Miracle agent for a single, fixed task and robot."""
    def __init__(self, **kwargs):
        self.type = "real_world"
        self.mode = 'single'
        self.encoder_type = kwargs.pop("encoder", "attention_conditioning")
        super().__init__(**kwargs)

    def _create_env(self, **kwargs) -> RealWorldEnv:
        return RealWorldEnv(**kwargs)

    # Robot-time isolation: whenever the training loop leaves a stepping phase
    # (rollout collection, evaluation) it enters a compute phase (advantage +
    # gradient epochs) that can run for minutes with the env untouched. pause()
    # drops the real arm's controller to Idle for that window -- with no active
    # FCI control mode, torch saturating the CPU cannot cause libfranka
    # communication_constraints_violation faults (the failure that killed long
    # runs). Stepping auto-re-engages, so no resume bookkeeping is needed.
    # Overridden HERE so the shared BaseAgent (sim suites) stays untouched.
    def interact(self, *args, **kwargs):
        try:
            return super().interact(*args, **kwargs)
        finally:
            self._pause_env()

    def evaluate(self, *args, **kwargs):
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            self._pause_env()

    def _append_trial_records(self, trial_records):
        """Plot each recorded real-world trajectory, then write compact JSONL."""
        # Importing/rendering with Matplotlib can be slow. Put the physical arm
        # in Idle before doing any post-rollout compute.
        self._pause_env()
        compact_records = {}
        plot_paths = []
        for robot, by_task in trial_records.items():
            compact_records[robot] = {}
            for task, by_variant in by_task.items():
                compact_records[robot][task] = {}
                for variant, trials in by_variant.items():
                    compact_trials = []
                    for trial in trials:
                        compact = dict(trial)
                        states = compact.pop("_trajectory_states", None)
                        if states is not None:
                            path = self._save_trial_trajectory_plot(
                                states, compact, robot=robot, task=task, variant=variant)
                            compact["trajectory_plot"] = str(path)
                            compact["trajectory_states"] = str(
                                path.with_suffix(".states.npz"))
                            plot_paths.append(path)
                        compact_trials.append(compact)
                    compact_records[robot][task][variant] = compact_trials
        super()._append_trial_records(compact_records)
        if plot_paths:
            print(f"Saved {len(plot_paths)} real-world trajectory plot(s) under "
                  f"{plot_paths[0].parent}")

    def _save_trial_trajectory_plot(self, states, trial, robot, task, variant):
        """Save one readable top-down XY plot for a real-world evaluation trial."""
        states = np.asarray(states, dtype=float)
        if states.ndim != 3 or states.shape[-1] < 2:
            raise ValueError(
                "trajectory states must have shape [time, entities, features>=2]; "
                f"got {states.shape}")

        num_entities = states.shape[1]
        names = list(trial.get("entity_names") or [])
        if len(names) != num_entities:
            names = [f"entity_{index}" for index in range(num_entities)]
        entity_types = list(trial.get("entity_types") or [])
        if len(entity_types) != num_entities:
            entity_types = [""] * num_entities
        robot_index = int(trial.get("robot_entity_index", num_entities - 1))
        if not 0 <= robot_index < num_entities:
            raise ValueError(
                f"robot_entity_index {robot_index} is outside {num_entities} entities")

        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        directory = (Path(self._result_dir(robot, task, variant)) /
                     f"{self.seed}.trajectories" /
                     f"eval_{self.evaluation_counter:03d}_step_{self.interaction_steps}")
        directory.mkdir(parents=True, exist_ok=True)
        trial_index = int(trial.get("trial_idx", 0))
        path = directory / f"trial_{trial_index:03d}.png"
        state_path = path.with_suffix(".states.npz")

        # Keep the numeric trace for quantitative sim-to-real overlays. The
        # JSONL record stores only this path, not the large state array itself.
        np.savez_compressed(
            state_path,
            states=states.astype(np.float32),
            entity_names=np.asarray(names),
            entity_types=np.asarray(entity_types),
            robot_entity_index=np.asarray(robot_index, dtype=np.int64),
        )

        fig, ax = plt.subplots(figsize=(8.5, 7), constrained_layout=True)
        colours = plt.get_cmap("tab10")
        for entity_index, (name, entity_type) in enumerate(zip(names, entity_types)):
            xy = states[:, entity_index, :2]
            valid = np.all(np.isfinite(xy), axis=1)
            xy = xy[valid]
            if not len(xy):
                continue

            is_robot = entity_index == robot_index
            is_goal = "goal" in entity_type.lower()
            colour = "black" if is_robot else colours(entity_index % 10)
            label = f"{name} (robot)" if is_robot else name
            if is_goal:
                ax.scatter(xy[0, 0], xy[0, 1], marker="D", s=90,
                           facecolors="none", edgecolors=[colour], linewidths=2,
                           label=f"{label} (goal)", zorder=3)
                continue

            ax.plot(xy[:, 0], xy[:, 1], color=colour,
                    linewidth=2.8 if is_robot else 2.0,
                    linestyle="--" if is_robot else "-", alpha=0.95,
                    label=label, zorder=2 if is_robot else 1)
            ax.scatter(xy[0, 0], xy[0, 1], color=colour, marker="o", s=45,
                       edgecolors="white", linewidths=0.8, zorder=4)
            ax.scatter(xy[-1, 0], xy[-1, 1], color=colour, marker="X", s=75,
                       edgecolors="white", linewidths=0.8, zorder=4)

        finite_xy = states[..., :2][np.all(np.isfinite(states[..., :2]), axis=-1)]
        extent = max(1.05, float(np.max(np.abs(finite_xy))) + 0.05) if finite_xy.size else 1.05
        ax.set_xlim(-extent, extent)
        ax.set_ylim(-extent, extent)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("MIRACLE x (normalized arena coordinates)")
        ax.set_ylabel("MIRACLE y (normalized arena coordinates)")
        score = trial.get("score_ever_max")
        score_text = "n/a" if score is None else f"{float(score):.3f}"
        ax.set_title(
            f"{task} · {variant} · evaluation {self.evaluation_counter} · "
            f"trial {trial_index}\nscore={score_text} · ○ start · × end")
        ax.grid(True, linewidth=0.6, alpha=0.35)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return path

    def _pause_env(self):
        pause = getattr(self.env, "pause", None)
        if pause is not None:
            pause()

    def predict_action(self, obs, info=None, *args, return_info=False, **kwargs):
        # num_envs=1: the algorithms' predict_action drops the batch dim; re-add it
        # so the batched buffers get num_envs=1 tensors, without patching anything.
        out = super().predict_action(obs, info, *args, return_info=return_info, **kwargs)
        if not return_info:
            return self._batch(out)
        action, prediction_info = out
        return self._batch(action), {k: self._batch(v) for k, v in prediction_info.items()}

    @staticmethod
    def _batch(value):
        if isinstance(value, np.ndarray) and value.ndim == 1:
            return value[None]
        if torch.is_tensor(value) and value.ndim == 0:
            return value.unsqueeze(0)
        return value
