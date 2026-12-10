#!/usr/bin/env python
"""Run a real-world Miracle experiment locally (single task, fixed robot).

Trains an alfa-d algorithm from the actionless demos and evaluates it on the
physical arena through RealWorldAgent. Without --arm/--camera this is an
offline sanity mode: a MOCK arm integrates actions kinematically (same control
path as the rig, including the attractor servo) and object poses default to
the static task layout. Attach hardware with:

  --arm franka            robot arm behind the shared planar-pusher controller
                          (driver details come from --robot_config, default
                          miracle/real_world/robot.yaml; kind franky_server
                          runs franky in a dedicated torch-free robot-server
                          process)
  --camera {zed,realsense,<index>}
                          live perception; ZED/RealSense take --camera_serial,
                          --stereo fuses both stereo views (anti-occlusion)

Realtime isolation (on by default with --arm): PPO updates run on the GPU when
available, torch's CPU thread pools are capped (--torch_threads) and the
training process can be pinned away from the robot server's cores
(--train_affinity, the complement of interface.server.cpu_affinity).

Local only -- no cluster submission.

Usage:
    # offline sanity loop (no hardware)
    uv run python scripts/run_realworld.py --task MoveToRegion --robot continuous \
        --algorithm GAIFO --seed 0

    # Franka + ZED, attractor regime through the robot server
    uv run python scripts/run_realworld.py --task FixColour --robot realrobot \
        --algorithm SMODICE --seed 0 --arm franka --camera zed --stereo \
        --train_affinity 0-5

    # short end-to-end check (2 PPO iterations' worth of robot steps)
    uv run python scripts/run_realworld.py --task MoveToRegion --robot realrobot \
        --algorithm PPO --seed 0 --arm franka --camera zed --budget 1000
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import os
import yaml

WANDB_PARAMS_FILE = Path(__file__).resolve().parents[1] / "wandb_params.yaml"


def load_wandb_params(path=WANDB_PARAMS_FILE):
    """Export keys from wandb_params.yaml as env vars so wandb.init can auth.

    The file is gitignored and optional; existing env vars take precedence.
    """
    if not path.exists():
        return
    data = yaml.safe_load(path.read_text()) or {}
    for key, value in data.items():
        if value is None:
            continue
        os.environ.setdefault(str(key), str(value))

# Production encoder assignment (same as the sim benchmark):
# IDM methods need the additive state-preserving readout, discriminative /
# occupancy methods the CLS-pooled one. Used when --encoder is not given.
IDM_ALGORITHMS = {"LABCO", "LAPO"}
# Reference algorithms consume the environment's dense PBRS reward (computed by
# the shared RewardCalculator from the perceived entity poses); IfO algorithms
# run reward-free. Mirrors build_paper_jobs.derive_reward.
REFERENCE_ALGORITHMS = {"PPO", "LAPO"}

def default_encoder(algorithm):
    return "attention_sum" if algorithm.upper() in IDM_ALGORITHMS else "attention_conditioning"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--robot", required=True,
                        help="sim robot type for the state container/embedding; use "
                             "'realrobot' with a real arm (production attractor/velocity "
                             "control), or 'continuous' for the offline mock loop")
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--encoder", default=None,
                        help="default: attention_sum for IDM algorithms, attention_conditioning otherwise")
    parser.add_argument("--variant", default="Demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm", choices=["franka"], default=None,
                        help="attach a real arm (default: none -> a mock arm that "
                             "integrates actions kinematically for offline testing)")
    parser.add_argument("--expect_control_regime", default=None,
                        choices=["attractor", "position"],
                        help="control regime this run's POLICY was trained for. "
                             "Preflight fails unless the rig config's "
                             "interface.control_regime matches it. Pass it whenever "
                             "deploying a checkpoint: a policy driving the other "
                             "regime yields plausible motion and a meaningless "
                             "score, not an error. Default: accept any production "
                             "regime.")
    parser.add_argument("--robot_config", default=None,
                        help="YAML for the arm interface (default: packaged robot.yaml). "
                             "interface.kind selects the driver: franky_server "
                             "(production, torch-free server) | franky | mock")
    parser.add_argument("--camera", default=None,
                        help="live perception source: 'zed', 'realsense', "
                             "a UVC device index, or a device path (default: none, "
                             "object poses stay at the task layout)")
    parser.add_argument("--camera_serial", default=None,
                        help="serial number to select one of several ZED/RealSense units")
    parser.add_argument("--stereo", action=argparse.BooleanOptionalAction, default=False,
                        help="fuse both stereo views so markers occluded by the pusher "
                             "pin in one view are recovered from the other (ZED/RealSense)")
    parser.add_argument("--wrist", default=None,
                        help="attach a wrist camera during the run (e.g. 'realsense'); off "
                             "by default -- it is a calibration-time aid and the guide uses "
                             "only the external camera during runs")
    parser.add_argument("--confirm_placement", action=argparse.BooleanOptionalAction, default=True,
                        help="block once at startup for a human to confirm the objects are on "
                             "the board (default on). Each (task, algo, stage, seed) pass is a "
                             "separate process, so a bulk session re-prompts every seed by "
                             "default; pass --no-confirm_placement for seeds after the first "
                             "once the board is confirmed and untouched between passes")
    parser.add_argument("--dense_reward", action=argparse.BooleanOptionalAction, default=None,
                        help="default: on for the reference algorithms (PPO/LAPO), off otherwise")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False,
                        help="show a tqdm bar for cumulative training interaction steps")
    parser.add_argument("--budget", type=int, default=None,
                        help="override the protocol interaction budget (short end-to-end checks)")
    parser.add_argument("--load_policy", default=None,
                        help="warm-start from a sim-pretrained checkpoint (from "
                             "run_sim_proxy.py --save_policy) and fine-tune on the robot; "
                             "the real interaction budget becomes the fine-tune budget")
    parser.add_argument("--load_strict", action=argparse.BooleanOptionalAction, default=True,
                        help="require an exact architecture match when loading (default on); "
                             "use --no-load_strict if sim/real encoders differ slightly")
    parser.add_argument(
        "--transfer_profile",
        choices=["conservative", "full"],
        default="conservative",
        help="fine-tuning behavior after --load_policy (default: conservative -- "
             "gentle small-LR adaptation of the acting module, IDM/representation "
             "frozen for the decoder algorithms; full enables the normal algorithm)",
    )
    parser.add_argument(
        "--eval_only", action="store_true",
        help="load and deterministically evaluate the checkpoint without updates",
    )
    parser.add_argument("--num_evaluations", type=int, default=None,
                        help="scored rollouts per --eval_only pass (real rollouts are slow; "
                             "default: protocol value)")
    parser.add_argument("--eval_tag", default=None,
                        help="label for this eval row (e.g. Demo / jitter) written to --eval_table")
    parser.add_argument("--eval_table", default=None,
                        help="append the --eval_only result as a CSV row "
                             "(algorithm,eval_tag,seed,variant,num_eval,success) for the real-robot table")
    parser.add_argument("--torch_threads", type=int, default=None,
                        help="cap torch's CPU thread pools so gradient updates cannot "
                             "starve the robot server's 1 kHz link (default: 2 with "
                             "--arm, uncapped otherwise)")
    parser.add_argument("--train_affinity", default=None,
                        help="pin THIS process to these cores, e.g. '0-5' or '0,2,4' -- "
                             "use the complement of interface.server.cpu_affinity")
    parser.add_argument("--run_tag", default=None,
                        help="namespaces benchmark_results/.../<seed>.npy under this tag so a "
                             "zero-shot pass, a fine-tune, a from-scratch reference, and a "
                             "curriculum stage at the same seed never overwrite each other "
                             "(default: auto-derived from --eval_only/--load_policy/--transfer_profile)")
    parser.add_argument("--best_checkpoint", nargs="?", const="__auto__", default="__auto__",
                        help="save the highest-eval checkpoint during training (GAIFO in "
                             "particular learns then collapses) -- default: "
                             "checkpoints/real_world/<task>_<algo>_<run_tag>_seed<seed>.best.pt; "
                             "pass --no-best_checkpoint to disable")
    parser.add_argument("--no-best_checkpoint", dest="best_checkpoint", action="store_const", const=None)
    parser.add_argument("--record_dir", default=None,
                        help="record the evaluation for video: SVO2 of the perception ZED, "
                             "SVO2 of --recording_camera, and a timestamped per-step state/"
                             "action/score log, under <record_dir>/<task>/<algorithm>/"
                             "<run_tag>_seed<seed>_<time>/ (see alfa_d/envs/rollout_recorder.py). "
                             "Requires a ZED --camera with an explicit --camera_serial")
    parser.add_argument("--recording_camera", default=None,
                        help="external video camera spec for --record_dir, e.g. zed:<serial>")
    parser.add_argument("--record_need", default=None,
                        help="with --record_dir: assess each trial against the paper trials of "
                             "the SAME checkpoint (alfa_d/envs/representative.py) and stop once "
                             "this many representative trials per outcome are recorded, e.g. "
                             "'success=1,failure=1'; --num_evaluations is then the trial budget")
    parser.add_argument("--record_max_stale_steps", type=int, default=None,
                        help="with --record_need: a trial whose policy acted on a perception "
                             "state older than 1 s in more than this many steps is not selected")
    parser.add_argument("--reset_manifest", default=None,
                        help="append this run's achieved post-reset entity states to a shared "
                             "JSON manifest, keyed by (robot, task, variant), for cross-algorithm "
                             "audit -- physical resets cannot be forced to a specific target, so "
                             "this records what was achieved under a shared --variant, not a "
                             "replayed per-trial pose")
    return parser.parse_args()


def parse_cores(spec):
    """'0-5', '0,2,4' or a mix ('0-3,6') -> set of core ids."""
    cores = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            cores.update(range(int(lo), int(hi) + 1))
        elif part:
            cores.add(int(part))
    return cores


def apply_realtime_isolation(args):
    """Keep training compute off the robot server's cores. Must run BEFORE
    importing alfa_d (which imports torch): the env vars bound the OpenMP/MKL
    pools at load time, and set_num_interop_threads only works before the pool
    starts. Everything degrades gracefully and is a no-op without the flags."""
    threads = args.torch_threads if args.torch_threads is not None else \
        (2 if args.arm else None)
    if threads:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    if args.train_affinity:
        try:
            cores = parse_cores(args.train_affinity)
            os.sched_setaffinity(0, cores)
            print(f"training process pinned to cores {sorted(cores)}")
        except (ValueError, OSError) as e:
            print(f"--train_affinity {args.train_affinity!r} not applied: {e}")
    if threads:
        import torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError:
            pass                    # interop pool already started; intra cap holds
        print(f"torch CPU threads capped at {threads}")

def effective_control_regime(args):
    """The rig's configured control regime, or None when it cannot be read.

    Recorded in the metadata sidecar: the eval tag distinguishes the two campaigns
    by convention, but a result must be traceable to the regime that produced it
    without relying on a naming convention holding.
    """
    try:
        from miracle.real_world.control import _load_config
        cfg = _load_config(args.robot_config)
    except Exception:
        return None
    return ((cfg or {}).get("interface") or {}).get("control_regime")


def preflight(args):
    """Fatal production checks before a real Franka run (skipped for mock/xArm)."""
    if args.arm != "franka":
        return
    from miracle.real_world.control import (
        _load_config, preflight_hardware_training, PreflightError)
    cfg = _load_config(args.robot_config)
    cores = parse_cores(args.train_affinity) if args.train_affinity else set()
    try:
        preflight_hardware_training(
            cfg, robot_type=args.robot, external_camera=args.camera,
            wrist=args.wrist, train_affinity_cores=cores,
            expected_regime=args.expect_control_regime)
    except PreflightError as e:
        raise SystemExit(f"[preflight] {e}")


def _checkpoint_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _representative_target(args):
    """Paper reference for the checkpoint being run, parsed from its handoff name
    <task>_<algo>_<stage>_seed<s>.best.pt, so the two can never disagree."""
    import re
    from alfa_d.envs.representative import ReferenceSet, RepresentativeTarget, competitor_trials
    m = re.fullmatch(rf"{args.task}_{args.algorithm}_(\w+?)_seed(\d+)\.best\.pt", Path(args.load_policy).name)
    if not m:
        raise SystemExit(f"--record_need: cannot read stage/seed from {args.load_policy} "
                         "(expected <task>_<algo>_<stage>_seed<s>.best.pt)")
    need = {k: int(v) for k, v in (kv.split("=") for kv in args.record_need.split(","))}
    reference = ReferenceSet(args.task, args.algorithm, m.group(1), int(m.group(2)),
                             competitors=competitor_trials(args.task, args.algorithm))
    return RepresentativeTarget(reference, need, max_stale_steps=args.record_max_stale_steps)


def _default_run_tag(args):
    """Namespace results by what kind of run this is, so forgetting --run_tag
    still can't silently collide a zero-shot pass with a fine-tune or a
    from-scratch reference at the same seed."""
    if args.eval_only:
        return f"eval_{args.eval_tag or 'untagged'}"
    if args.load_policy:
        return f"ft{args.budget or 'default'}_{args.transfer_profile}"
    return "scratch"


def _update_reset_manifest(agent, args):
    """Append this run's achieved post-reset entity states to a cross-algorithm
    manifest, keyed by (robot, task, variant). Physical resets cannot be forced
    to a specific target -- the arm's autoreset only guarantees a distribution
    (nominal within ~8mm, or the wider jittered variant) -- so this is an audit
    trail of what each algorithm's trials were actually drawn from, not a
    replayed identical reset. Comparing achieved_reset_state across algorithms'
    entries for the same key is how you check the resets were comparable."""
    manifest_path = Path(args.reset_manifest)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for robot in agent.results:
        for task in agent.results[robot]:
            for variant in agent.results[robot][task]:
                directory = Path(agent._result_dir(robot, task, variant))
                trials_file = directory / f"{agent.seed}.trials.jsonl"
                if not trials_file.exists():
                    continue
                trials = [json.loads(line) for line in trials_file.read_text().splitlines() if line.strip()]
                key = f"{robot}/{task}/{variant}"
                entry_key = f"{args.algorithm}_seed{args.seed}_{agent.run_tag}"
                manifest.setdefault(key, {})[entry_key] = {
                    "n_trials": len(trials),
                    "achieved_reset_states": [t["achieved_reset_state"] for t in trials],
                }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"[reset_manifest] updated {manifest_path}")


def _append_eval_row(agent, args):
    """Append one --eval_only result to the real-robot eval table (CSV)."""
    import csv
    scores = [s[-1] for r in agent.results.values() for t in r.values()
              for v in t.values() if (s := v.get("scores"))]
    success = sum(scores) / len(scores) if scores else float("nan")
    n = agent.num_evaluations
    path = Path(args.eval_table)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            # `task` is first and mandatory: a session evaluates several tasks into one
            # --eval_table, and without it MoveToRegion and FixColour rows are
            # indistinguishable after the fact. Older CSVs lack the column; the collector
            # treats a missing `task` as unknown rather than dropping the row.
            w.writerow(["task", "algorithm", "eval_tag", "seed", "variant",
                        "num_eval", "success"])
        w.writerow([args.task, args.algorithm, args.eval_tag or "", args.seed,
                    args.variant, n, f"{success:.4f}"])
    print(f"[eval_table] {args.algorithm} tag={args.eval_tag} seed={args.seed} "
          f"success={success:.4f} -> {path}")


def main():
    args = parse_args()
    if args.eval_only and not args.load_policy:
        raise SystemExit("--eval_only requires --load_policy")
    if args.record_dir:
        # Without a serial the ZED SDK opens the first unit it enumerates, which on
        # a two-ZED rig can silently make the video camera the perception camera.
        if args.camera != "zed" or not args.camera_serial:
            raise SystemExit("--record_dir needs --camera zed --camera_serial <perception serial>")
        if args.recording_camera and args.recording_camera.endswith(f":{args.camera_serial}"):
            raise SystemExit("--recording_camera must be a different unit than the perception camera")
    if args.record_need and not (args.record_dir and args.load_policy):
        raise SystemExit("--record_need needs --record_dir and --load_policy")
    load_wandb_params()
    apply_realtime_isolation(args)          # before alfa_d/torch import
    encoder = args.encoder or default_encoder(args.algorithm)
    dense_reward = (args.dense_reward if args.dense_reward is not None
                    else args.algorithm.upper() in REFERENCE_ALGORITHMS)
    protocol_override = {"eval_variant": [args.variant]}
    if args.budget:
        protocol_override["interaction_budget"] = args.budget
    if args.num_evaluations:
        protocol_override["num_evaluations"] = args.num_evaluations
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import alfa_d

    preflight(args)                         # fatal on a bad hardware-training setup

    agent = alfa_d.RealWorldAgent(
        task=args.task,
        robot_type=args.robot,
        seed=args.seed,
        encoder=encoder,
        variant=args.variant,
        use_wandb=args.wandb,
        show_progress=args.progress,
        dense_reward=dense_reward,
        canonicalize_robot=True,
        benchmark_protocol_override=protocol_override,
        # hardware wiring (arm=None -> true offline mock loop)
        arm=args.arm,
        camera=args.camera,
        camera_serial=args.camera_serial,
        stereo=args.stereo,
        wrist=args.wrist,
        robot_config=args.robot_config,
        confirm_placement=args.confirm_placement,
    )
    agent.run_tag = args.run_tag or _default_run_tag(args)
    # An eval-only run writes one aggregate curve for this run_tag/seed. If the
    # same cell is intentionally rerun, keep its trial sidecar consistent with
    # the aggregate and metadata files, which are replaced at the same path.
    agent.replace_existing_trial_records = bool(args.eval_only)
    # Provenance for the result sidecar.  Without --arm the run is an offline
    # mock loop, and its curve must never be collected as a hardware result;
    # collect_real_eval_table.py keys off `hardware.is_hardware`.
    agent.run_metadata = {
        "hardware": {
            "is_hardware": bool(args.arm),
            "arm": args.arm,
            "camera": args.camera,
            "stereo": bool(args.stereo),
            "wrist": args.wrist,
            "robot_config": args.robot_config,
            "control_regime": effective_control_regime(args),
            "expect_control_regime": args.expect_control_regime,
        },
        "transfer": {
            "load_policy": args.load_policy,
            "source_checkpoint_sha256": _checkpoint_sha256(args.load_policy) if args.load_policy else None,
        },
        "contract": "masked_xy_v1",
    }
    agent.run_metadata["transfer"].update({
        "profile": args.transfer_profile if args.load_policy else None,
        "eval_only": bool(args.eval_only),
    })
    agent.deterministic_eval = True

    if args.best_checkpoint and not args.eval_only:
        base = args.best_checkpoint
        if base == "__auto__":
            base = f"checkpoints/real_world/{args.task}_{args.algorithm}_{agent.run_tag}_seed{args.seed}"
        agent.best_checkpoint_path = (base[:-3] if base.endswith(".pt") else base) + ".best.pt"

    recorder = None
    if args.record_dir:
        import time
        from alfa_d.envs.rollout_recorder import RolloutRecorder
        session = (Path(args.record_dir) / args.task / args.algorithm /
                   f"{agent.run_tag}_seed{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}")
        recorder = RolloutRecorder(
            session, agent.env, recording_camera=args.recording_camera,
            robot_config=args.robot_config,
            metadata={"args": vars(args), "run_tag": agent.run_tag, **agent.run_metadata})
        if args.record_need:
            recorder.target = _representative_target(args)
            recorder.metadata["representative_need"] = recorder.target.need
            recorder.metadata["representative_reference"] = recorder.target.reference.source
            if recorder.done:
                raise SystemExit(f"--record_need {args.record_need}: nothing to record "
                                 f"(paper outcomes for this checkpoint: {dict(recorder.target.reference.counts)})")
        recorder.start()
        agent.env.recorder = recorder

    try:
        algorithm = alfa_d.ALGORITHMS[args.algorithm](agent)  # sets agent.algorithm
        if args.load_policy:
            # Sim->real transfer: load the sim-pretrained weights, then zero the
            # step counter so the real interaction budget is a fresh FINE-TUNE
            # budget (the sim counter would otherwise skip real training).
            payload = agent.load_policy(args.load_policy, strict=args.load_strict)
            agent.interaction_steps = 0
            # A warm-started run must never redo one-time offline pretraining
            # (LAPO's latent IDM/world-model/latent-policy stage): under `full`
            # this flag used to stay False and the pretraining silently
            # overwrote the transferred weights before a single real update ran.
            algorithm.skip_pretrain = True
            if args.eval_only:
                algorithm.validate_transfer_source(payload)
            else:
                algorithm.configure_transfer(args.transfer_profile, payload)
                agent.run_metadata["transfer"]["effective_config"] = algorithm.effective_transfer_config()
                print(
                    f"warm-started from {args.load_policy}; "
                    f"profile={args.transfer_profile}; fine-tuning for "
                    f"{agent.interaction_budget} real robot steps"
                )
                # k=0 measurement: score the transferred policy BEFORE any real
                # update, so the fine-tune curve can separate transfer quality
                # (this point) from adaptation (everything after it) -- without
                # it, a good final score cannot be attributed to either.
                agent.evaluate()
        if args.eval_only:
            agent.evaluate()
            if args.eval_table:
                _append_eval_row(agent, args)
        else:
            algorithm.run()
    finally:
        if recorder is not None:
            recorder.close()            # before agent.close() releases the perception camera
        agent.close()

    if args.reset_manifest:
        _update_reset_manifest(agent, args)

if __name__ == "__main__":
    main()
