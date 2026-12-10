#!/usr/bin/env python
"""Fast MuJoCo sim proxy of the real attractor-controlled pusher.

Runs the MIRACLE `pointmass` robot -- repurposed as a floating attractor-driven
ball that pushes objects with real contact physics (see
MIRACLE/miracle/entities/robots/pointmass_robot.py) -- as a stand-in for the
real Franka attractor rig. Because it is pure sim it runs at ~hundreds of
steps/s, so a 10k run finishes in seconds and a full algorithm x seed sweep in
minutes, letting you tune hyperparameters without burning real robot time.

Staged sim2real curriculum:
  Stage A -- train on Demo (fixed layout) from scratch -> a strong clean policy.
  Stage B -- warm-start (--load_policy) from the Demo checkpoint and fine-tune on
             --train_variant TestJitter (bounded per-episode object position/
             rotation jitter), the object-noise proxy for real perception error.
Keep the checkpoint from each stage so the robot can be tested after each.
`--train_variant` sets the TRAINING reset distribution (default Demo); it is
distinct from `--eval_variant` (what best-checkpoint selection is scored on).

This is a thin wrapper over the standard sim MiracleAgent (same as run_job), with
per-algorithm encoder/reward defaults matching scripts/run_realworld.py. Results
save to benchmark_results/miracle/single/pointmass/<task>/<eval_variant>/<Algo>/
<encoder>/<seed>.npy, consumable by the existing collection scripts.

Example:
    # Stage A (Demo, from scratch)
    uv run python scripts/run_sim_proxy.py --algorithm PPO --seed 0 --interaction_budget 200000
    # Stage B (object-noise, warm-started from the Demo checkpoint)
    uv run python scripts/run_sim_proxy.py --algorithm PPO --seed 0 \
      --train_variant TestJitter --interaction_budget 100000 --stage jitter \
      --load_policy checkpoints/sim_proxy/FixColour_PPO_Demo_seed0.best.pt
"""
import argparse
import os
import sys
from pathlib import Path

import yaml

WANDB_PARAMS_FILE = Path(__file__).resolve().parents[1] / "wandb_params.yaml"


def load_wandb_params(path=WANDB_PARAMS_FILE):
    """Export keys from wandb_params.yaml as env vars so wandb.init can auth.

    Mirrors run_job.py's loader -- the file is gitignored and optional; existing
    env vars take precedence. --wandb otherwise fails non-interactively (no TTY
    to prompt for a login) whenever the submitting shell hasn't already exported
    WANDB_API_KEY itself.
    """
    if not path.exists():
        return
    data = yaml.safe_load(path.read_text()) or {}
    for key, value in data.items():
        if value is None:
            continue
        os.environ.setdefault(str(key), str(value))

# Per-algorithm encoder/reward assignment -- identical to run_realworld.py so the
# sim proxy and the real rig use the same conventions.
IDM_ALGORITHMS = {"LABCO", "LAPO"}
REFERENCE_ALGORITHMS = {"PPO", "LAPO"}


def default_encoder(algorithm):
    return "attention_sum" if algorithm.upper() in IDM_ALGORITHMS else "attention_conditioning"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="FixColour")
    p.add_argument("--algorithm", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_variant", default="Demo",
                   help="TRAINING reset distribution (default Demo -- fixed layout). "
                        "TestJitter adds bounded per-episode object position/rotation jitter "
                        "(the object-noise curriculum stage); warm-start it from a Demo checkpoint")
    p.add_argument("--eval_variant", default=None,
                   help="variant scored for eval + best-checkpoint selection (default: --train_variant)")
    p.add_argument("--encoder", default=None,
                   help="default: attention_sum for IDM algorithms, attention_conditioning otherwise")
    p.add_argument("--interaction_budget", type=int, default=100000,
                   help="sim step budget (default 100000). Stage A Demo ~200000; a warm-started "
                        "object-noise stage B ~100000")
    p.add_argument("--eval_interval", type=int, default=None,
                   help="steps between eval points (default: budget//25, min 200 -- sim eval is cheap)")
    p.add_argument("--num_evaluations", type=int, default=10,
                   help="rollouts averaged per eval point (default 10)")
    p.add_argument("--dense_reward", action=argparse.BooleanOptionalAction, default=None,
                   help="default: on for reference algorithms (PPO/LAPO), off otherwise")
    p.add_argument("--load_policy", default=None,
                   help="warm-start from a checkpoint and continue training (sim curriculum stage B); "
                        "resets the step counter so the budget is a fresh fine-tune budget")
    p.add_argument("--lr_scale", type=float, default=1.0,
                   help="on warm-start, scale every optimizer learning rate by this factor for a "
                        "gentle fine-tune that preserves the loaded policy (e.g. 0.1 for the "
                        "object-noise stage; default 1.0 = unchanged). Ignored if "
                        "--transfer_profile is given -- that path takes precedence")
    p.add_argument("--control_regime", default=None,
                   choices=["attractor", "position", "velocity"],
                   help="pointmass control law for THIS run, mirroring the rig's "
                        "robot.yaml interface.control_regime. Default (unset) leaves the "
                        "class value, i.e. 'attractor' -- the production regime. 'position' "
                        "has NO persistent target (absolute target recomputed from the "
                        "current pose each step, capped at MAX_STEP_NORM), so the "
                        "integrate-to-the-rail failure mode cannot occur; note the sim "
                        "analog only partially converges per step while the real act() is a "
                        "blocking move that completes, so sim/real fidelity in this regime "
                        "is not yet established. Applied before the agent is built, because "
                        "the vector env forks subprocess workers.")
    p.add_argument("--shape_radius", type=float, default=None,
                   help="build-time block radius for THIS proxy run, in normalised arena "
                        "units (1.0 = 275 mm). The benchmark's SHAPE_RAD is "
                        "shape-independent (0.12 = 33 mm circumradius) while the printed "
                        "objects are inscribed around a fixed ArUco tag and differ: the "
                        "pentagon measures 25.5 mm circumradius, the square 40.3 mm. "
                        "Only the geometry changes -- get_size() still reports SHAPE_RAD, "
                        "so the observation stays consistent with the recorded "
                        "demonstrations. Applied before the agent is built, because the "
                        "vector env forks subprocess workers.")
    p.add_argument("--adapt_pretrain", action="store_true",
                   help="on warm start, RE-RUN the algorithm's offline pre-training stage "
                        "instead of skipping it. Only LAPO reads `skip_pretrain`, so by "
                        "default LAPO alone freezes its latent action model in stage B "
                        "while LABCO/GAIFO/SMODICE keep adapting theirs -- an asymmetry "
                        "in the comparison. Note the two are not equivalent forms of "
                        "adaptation: LAPO's IDM trains on agent.offline_buffer (the "
                        "demonstrations, identical in both stages), whereas GAIFO's "
                        "discriminator and LABCO's IDM see online interaction data. "
                        "Re-running LAPO's pre-training therefore re-anchors the policy "
                        "to a BC fit rather than adapting it to the shifted distribution.")
    p.add_argument("--pre_training_transitions", type=int, default=None,
                   help="override LABCO's IDM data-collection size (also its per-iteration "
                        "collection: refinement rounds take alpha*this). The real_world value "
                        "(2048) is sized for the 10k robot budget; at the 100k sim-proxy budget "
                        "it undersamples object-interaction transitions, which is the measured "
                        "failure mode on FixColour (random exploration moves objects 1.4%% of "
                        "the time vs 22.9%% in the demos the IDM must label).")
    p.add_argument("--collection_steps", type=int, default=None,
                   help="override the per-iteration collection size (all collections\n"
                        "after the first). LABCO otherwise derives it as alpha *\n"
                        "pre_training_transitions, which makes a coverage sweep also a\n"
                        "sweep over the number of policy updates a fixed budget allows.\n"
                        "Set it to hold the update count fixed across coverage arms.")
    p.add_argument("--entropy_coef", type=float, default=None,
                   help="override the resolved entropy_coef on the constructed algorithm. "
                        "The miracle/pointmass scope pins it to 0.0, which was derived to "
                        "maximise Demo convergence under deterministic eval; that same "
                        "collapsed sigma leaves no exploration for a warm-started fine-tune "
                        "to adapt with. Applied after construction and after any transfer "
                        "profile, so it wins over both.")
    p.add_argument("--transfer_profile", choices=["conservative", "full"], default=None,
                   help="on warm-start, run the SAME algorithm.configure_transfer(profile, ...) "
                        "path run_realworld.py uses for the robot, instead of the ad hoc "
                        "--lr_scale rescale. Use this to tune real-world fine-tuning "
                        "hyperparameters in sim: the sim screen then exercises the exact update "
                        "process (collection size, epochs, frozen modules, per-group LR) that "
                        "will run on hardware, not just a scaled-LR approximation of it")
    p.add_argument("--stage", default=None,
                   help="checkpoint stage label (default: --train_variant); checkpoints save to "
                        "checkpoints/sim_proxy/<task>_<algo>_<stage>_seed<seed>.{best,final}.pt")
    p.add_argument("--eval_scales", default=None,
                   help="comma-separated jitter scales to evaluate at EVERY eval point "
                        "(e.g. '0,0.25,0.5,1'). Gives per-scale learning curves and makes "
                        "best-checkpoint selection robustness-aware, since selection uses the "
                        "mean over eval variants. Costs ~1 extra eval pass per scale")
    p.add_argument("--eval_extra_variants", default=None,
                   help="comma-separated named variants appended to the eval set, e.g. "
                        "'RealResetJitter'. Note RealResetJitter is NOT reachable via "
                        "--eval_scales: jitter_scale scales JITTER_*_BOUND, while "
                        "RealResetJitter uses the separate REAL_RESET_*_BOUND constants")
    p.add_argument("--select_variant", default=None,
                   help="score THIS eval variant for best-checkpoint selection instead of "
                        "the mean over all eval variants. Use the regime the checkpoint "
                        "will be deployed under (e.g. RealResetJitter), so the shipped "
                        "policy is the one that is best there rather than best on average")
    p.add_argument("--eval_scale_variant", default="TestJitter",
                   help="variant whose jitter magnitude --eval_scales scales (scale 0 == Demo)")
    p.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=False,
                   help="ramp reset jitter over training instead of a fixed train variant. "
                        "Targets the discriminator failure mode: the demonstrations are a FIXED "
                        "canonical-layout set, so training on jitter from scratch hands the "
                        "discriminator a free separator ('the agent starts in the wrong place') "
                        "that carries no task information. Starting at scale 0 (== Demo) forces "
                        "task-relevant features first")
    p.add_argument("--curriculum_target", type=float, default=1.0,
                   help="maximum jitter_scale reached at the end of training (1.0 = nominal variant)")
    p.add_argument("--curriculum_hold", type=float, default=0.25,
                   help="fraction of training held at pure Demo before the ramp starts")
    p.add_argument("--curriculum_variant", default="TestJitter",
                   help="variant whose jitter magnitude is ramped")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--save_policy", nargs="?", const="__auto__", default="__auto__",
                   help="save the trained policy for the next stage / sim->real transfer "
                        "(default: checkpoints/sim_proxy/<task>_<algo>_<stage>_seed<seed>); "
                        "pass --no-save_policy to skip")
    p.add_argument("--no-save_policy", dest="save_policy", action="store_const", const=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.wandb:
        load_wandb_params()
    encoder = args.encoder or default_encoder(args.algorithm)
    dense_reward = (args.dense_reward if args.dense_reward is not None
                    else args.algorithm.upper() in REFERENCE_ALGORITHMS)
    eval_variant = args.eval_variant or args.train_variant
    stage = args.stage or args.train_variant
    eval_interval = args.eval_interval or max(200, args.interaction_budget // 25)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import alfa_d
    from miracle import ENV_CONFIGS
    if args.control_regime is not None:
        from miracle.entities.robots.pointmass_robot import PointMassRobot
        PointMassRobot.CONTROL_REGIME = args.control_regime
        agent_note = f"control regime override: {args.control_regime}"
        print(agent_note)

    if args.shape_radius is not None:
        from miracle.tasks.base import BaseTask
        BaseTask.TRANSFER_SHAPE_RAD = args.shape_radius
        print(f"block build radius override: {args.shape_radius:.4f} "
              f"({args.shape_radius * 275:.1f} mm) -- observation keeps "
              f"SHAPE_RAD = {BaseTask.SHAPE_RAD:.4f} ({BaseTask.SHAPE_RAD * 275:.1f} mm)")

    # One synthetic variant per jitter scale, all evaluated every point: gives the
    # per-scale curves AND robustness-aware best-checkpoint selection (selection uses
    # the mean over eval variants, so a Demo-only list is blind to robustness).
    eval_variants = [eval_variant]
    if args.eval_scales:
        scales = [float(s) for s in args.eval_scales.split(",") if s.strip() != ""]
        variants = ENV_CONFIGS[args.task]["variants"]
        base_cfg = variants[args.eval_scale_variant]
        eval_variants = []
        for s in scales:
            name = f"{args.eval_scale_variant}_s{s:g}"
            cfg = dict(base_cfg)
            cfg["jitter_scale"] = s
            variants[name] = cfg
            eval_variants.append(name)
    for extra in (args.eval_extra_variants or "").split(","):
        extra = extra.strip()
        if extra and extra not in eval_variants:
            eval_variants.append(extra)

    protocol_override = {
        "eval_variant": eval_variants,
        "interaction_budget": args.interaction_budget,
        "eval_interval": eval_interval,
        "num_evaluations": args.num_evaluations,
    }

    robot = "pointmass"                     # the repurposed attractor pusher
    agent = alfa_d.MiracleAgent(
        tasks=[args.task],
        robot_types=[robot],
        seed=args.seed,
        encoder=encoder,
        mode="single",
        use_wandb=args.wandb,
        show_progress=args.progress,
        reward_mode="none",
        dense_reward=dense_reward,
        canonicalize_robot=True,
        benchmark_protocol_override=protocol_override,
    )
    agent.run_tag = stage   # namespace results by stage, else two stages clobber one .npy

    # TRAINING reset distribution. Demo -> None (env default clean layout); a
    # non-Demo variant is injected on every training reset via agent.train_options.
    if args.curriculum:
        import numpy as _np
        agent.train_options = {
            "task_name": args.task,
            "robot_type": robot,
            "variant_config": dict(ENV_CONFIGS[args.task]["variants"][args.curriculum_variant]),
        }
        _rng = _np.random.RandomState(args.seed)
        _hold, _target = args.curriculum_hold, args.curriculum_target

        def _schedule(progress, rng=_rng, hold=_hold, target=_target):
            # U(0, s_max) per reset with s_max ramping: keeps scale~0 (where the demos
            # live) in the mix and widens continuously instead of in discrete shocks.
            s_max = target * min(1.0, max(0.0, (progress - hold) / max(1e-9, 1.0 - hold)))
            return float(rng.uniform(0.0, s_max)) if s_max > 0 else 0.0

        agent.jitter_curriculum = _schedule
    elif args.train_variant != "Demo":
        agent.train_options = {
            "task_name": args.task,
            "robot_type": robot,
            "variant_config": ENV_CONFIGS[args.task]["variants"][args.train_variant],
        }

    agent.run_metadata = {
        "sim_proxy": {
            "robot": robot,
            "control": "attractor",
            "stage": stage,
            "train_variant": args.train_variant,
            "eval_variant": eval_variant,
            "load_policy": args.load_policy,
            "contract": "masked_xy_v1",   # world-aligned proxy + canonical robot token
            "note": "sim proxy of the real attractor pusher; not a real-hardware result",
        }
    }
    agent.deterministic_eval = True   # policy-mean eval -> reliable best-checkpoint selection

    # transfer checkpoints: *.best.pt (highest eval, captured during run) + *.final.pt
    base = None
    if args.save_policy is not None:
        base = args.save_policy
        if base == "__auto__":
            base = (f"checkpoints/sim_proxy/{args.task}_{args.algorithm}"
                    f"_{stage}_seed{args.seed}")
        base = base[:-3] if base.endswith(".pt") else base
        agent.best_checkpoint_path = base + ".best.pt"

    agent.selection_variant = args.select_variant
    algorithm = alfa_d.ALGORITHMS[args.algorithm](agent)

    # warm-start (curriculum stage B): load prior-stage weights, reset the step
    # counter to a fresh budget, and skip any one-time offline pretraining so the
    # loaded model is not clobbered (LAPO honors skip_pretrain).
    if args.load_policy:
        import torch
        payload = agent.load_policy(args.load_policy, strict=True)
        agent.interaction_steps = 0
        algorithm.skip_pretrain = not args.adapt_pretrain
        if args.transfer_profile:
            # Exercise the SAME update process run_realworld.py's
            # configure_transfer() would apply on the robot (collection size,
            # epochs, frozen modules, per-group LR) instead of an ad hoc
            # LR rescale, so hyperparameters tuned here transfer to hardware.
            algorithm.configure_transfer(args.transfer_profile, payload)
            agent.run_metadata["sim_proxy"]["transfer_effective_config"] = (
                algorithm.effective_transfer_config())
            print(f"warm-started from {args.load_policy}; training {args.algorithm} on "
                  f"{args.train_variant} for {args.interaction_budget} steps "
                  f"(transfer_profile={args.transfer_profile})")
        elif args.lr_scale != 1.0:
            # gentle fine-tune: shrink only the ACTING module LR (actor/policy/
            # decoder) so the warm-started policy adapts to the noise without
            # forgetting. Value/critic/discriminator/IDM heads stay at full LR --
            # e.g. starving SMODICE's value head collapses its weighted-BC target.
            policy_groups = {"actor", "policy", "decoder"}
            skip_optims = ("value", "critic", "disc", "inverse", "idm", "world")
            for name, attr in vars(algorithm).items():
                if not isinstance(attr, torch.optim.Optimizer):
                    continue
                judgement_optim = any(k in name.lower() for k in skip_optims)
                for group in attr.param_groups:
                    gname = (group.get("name") or "").lower()
                    if gname in policy_groups or (not gname and not judgement_optim):
                        group["lr"] *= args.lr_scale
            print(f"warm-started from {args.load_policy}; training {args.algorithm} on "
                  f"{args.train_variant} for {args.interaction_budget} steps "
                  f"(policy lr_scale={args.lr_scale})")

        # k=0 measurement, mirroring run_realworld.py: score the warm-started policy
        # BEFORE any update on the new reset regime. Without it the first curve point
        # sits one eval interval in (budget//25 -- 4000 steps at the 100k stage-B
        # budget), so a "zero-shot" number read off the curve would silently include
        # that much adaptation, and Delta_zero could not be separated from Delta_adapt.
        # Stage C is meant to rehearse the hardware fine-tune, so the two runners have
        # to measure the same thing at the same point.
        #
        # This measurement must NOT compete for best-checkpoint selection. It scores the
        # policy we just loaded, so letting it into the comparison makes ".best.pt" the
        # UNCHANGED source checkpoint whenever fine-tuning does not strictly beat it --
        # which is what happened: every stage-B checkpoint was saved at step 0 with the
        # Demo weights, and the curriculum stage never reached the robot. Suppress
        # best-saving for this one call, then restore it.
        _best_path, agent.best_checkpoint_path = agent.best_checkpoint_path, None
        agent.evaluate()
        agent.best_checkpoint_path = _best_path

    if args.collection_steps is not None:
        algorithm.collection_steps = args.collection_steps
        agent.run_metadata["sim_proxy"]["collection_steps_override"] = args.collection_steps
        print(f"collection_steps override: {args.collection_steps}")

    if args.pre_training_transitions is not None:
        algorithm.pre_training_transitions = args.pre_training_transitions
        agent.run_metadata["sim_proxy"]["pre_training_transitions_override"] = args.pre_training_transitions
        print(f"pre_training_transitions override: {args.pre_training_transitions}")

    if args.entropy_coef is not None:
        # After construction AND after configure_transfer (whose `settings` block also
        # writes entropy_coef), so an explicit sweep value wins over the profile.
        algorithm.entropy_coef = args.entropy_coef
        agent.run_metadata["sim_proxy"]["entropy_coef_override"] = args.entropy_coef
        print(f"entropy_coef override: {args.entropy_coef}")

    algorithm.run()

    if base is not None:
        agent.save_policy(base + ".final.pt")
        best = base + ".best.pt"
        print(f"sim policy saved: {best} (best eval={agent.best_eval_score:.3f}) "
              f"+ {base}.final.pt")

    agent.close()


if __name__ == "__main__":
    main()
