# Alfa-d

Agent-agnostic Learning from Action-less demonstrations (Alfa-d) contains the
imitation-from-observation methods and reward-using reference baselines evaluated
on the MIRACLE benchmark, together with the pipeline that runs each reported
experiment and produces its figures and tables. The experiments cover the
single-pair simulation grid, the Gym Pendulum and D4RL diagnostics, the
shared-policy regimes and the physical MIRACLE-Real evaluation.

> This repository accompanies the paper [*MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift*](https://arxiv.org/abs/2612.16936)
> ([video](https://youtu.be/QmpJoKhQCB4)). The benchmark itself (environments, tasks, robots,
> scoring, real-world perception and control, and the fabrication kit) is the companion
> [MIRACLE](https://github.com/Alonso94/MIRACLE) repository.

<div align="center">
  <img src="docs/images/overview.png" alt="MIRACLE overview" width="900" />
  <br>
  <em>The MIRACLE benchmark: task-specific actionless demonstrations are shared across target
  embodiments (A), the same policies are evaluated under graded initial-state shift (B), and
  policies trained in a calibrated point-mass simulation are deployed zero-shot on a Franka arm (C).</em>
</div>

## What Alfa-d provides

* Eight imitation-from-observation methods and two reward-using references (PPO, LAPO)
  behind one agent interface, trainable per task-embodiment pair, per body over tasks,
  per task over bodies, or as one joint policy.
* A job generator and SLURM scripts that turn the paper's stage definitions into
  seeded, namespaced runs with metadata sidecars.
* Evaluation along the `TestJitter` ladder at every evaluation point, so robustness
  to initial-state shift is measured on the same policies that produce the learning curves.
* Training in the calibrated point-mass simulation and zero-shot deployment on the
  Franka arm of MIRACLE-Real.
* Collection scripts that turn the runs into every figure and table in the paper,
  for example:

<div align="center">
  <img src="docs/images/results_grid_Demo.png" alt="Learning-curve grid" width="800" />
  <br>
  <em>Learning curves for every task-embodiment pair on the nominal <code>Demo</code>
  distribution (rows: embodiments, columns: tasks), from <code>collect_paper_results.py</code>.</em>
  <br><br>
  <img src="docs/images/dose_response_grid.png" alt="Reset-jitter dose-response grid" width="800" />
  <br>
  <em>Final score of the same policies as the reset-jitter scale &lambda; grows, from
  <code>collect_paper_results.py</code>.</em>
</div>

The full list of figures and tables and their scripts is in
[Figures and tables](#4-figures-and-tables).

## Layout and installation

The two repositories are used side by side; `pyproject.toml` installs MIRACLE
from `../MIRACLE` in editable mode.
```bash
git clone https://github.com/Alonso94/MIRACLE.git
git clone https://github.com/Alonso94/Alfa-d.git
```
```
code/
  MIRACLE/   benchmark package (miracle)
  Alfa-d/    this repository (alfa_d)
```
```bash
pip install uv
cd Alfa-d
uv sync                      # simulation, D4RL (Minari) and result collection
uv sync --extra realworld    # + hardware dependencies (franky, OpenCV, RealSense, ZED SDK on Linux)
```
Weights & Biases logging is optional (`--wandb`); credentials can be supplied in an
untracked `wandb_params.yaml` (key/value pairs exported as environment variables).

```
src/alfa_d/
  agents/       MiracleAgent, GymAgent, D4RLAgent, RealWorldAgent: own the environment,
                demonstration/replay data, encoder, training loop, evaluation
  algorithms/   PPO, LAPO, LABCO, GAIFO, SMODICE (MIRACLE), DIFO, IQLearn, LSIQ,
                OSMODICE, DILO (Gym/D4RL diagnostics) and SAC (trains the Gym
                Pendulum demonstrator); see docs/ALGORITHMS.md
  encoders/     identity, direct_conditioning (single-state Gym inputs) and the
                multi-entity attention encoder
                (attention_conditioning: CLS readout; attention_sum: additive readout)
  envs/         MIRACLE, Gym, D4RL (Minari) and real-world environment wrappers
configs/
  benchmark/    paper_experiments.yaml (stages), env_protocol.yaml (budgets, evaluation)
  algorithm/    base hyperparameters per algorithm
  encoder/      encoder architectures
  config_overrides/  suite-specific hyperparameters (miracle, d4rl, real_world, transfer)
  cluster/      example SLURM profile
scripts/        entrypoints, result collection and figure/table generation
slurm/          one array script per paper stage
```

## Methods and encoders

| Method | Family | Reward | Default encoder |
|---|---|---|---|
| PPO\* | on-policy RL | dense task reward | `attention_conditioning` |
| LAPO\* | latent-action policy + PPO fine-tuning | dense task reward | `attention_sum` |
| LABCO | inverse-model action labelling (BCO) | none | `attention_sum` |
| GAIFO | adversarial state-transition matching | none | `attention_conditioning` |
| SMODICE | state-occupancy matching (DICE) | none | `attention_conditioning` |
| DIFO, IQLearn, LSIQ, OSMODICE, DILO | Gym and D4RL diagnostics only | none | `attention_conditioning` (D4RL) |

All ten methods run in the Gym Pendulum and D4RL diagnostics; the Gym stage uses
`direct_conditioning` for every method.

\* Reference methods that observe the task reward. Reward wiring is derived from
the algorithm (`reference_algorithms` in `paper_experiments.yaml`): references get
MIRACLE's dense shaped reward, imitation-from-observation methods run reward-free.
The encoder is remapped per algorithm family by `encoder_by_algorithm`.

## Evaluation protocol

* Evaluation uses deterministic (policy-mean) actions, 10 episodes per evaluation
  point and 50 evenly spaced points per run (`env_protocol.yaml`).
* Each vectorised sub-environment is seeded separately, so the 10 evaluation
  episodes are distinct draws of the reset distribution (`Demo` is a single fixed
  layout by construction).
* Training uses the `Demo` reset distribution. Robustness is measured on the
  `TestJitter` ladder: the variant key `jitter_scale` scales the jitter bounds,
  with lambda in {0.25, 0.5, 1, 1.5, 2} (`0` is exactly `Demo`), evaluated at every
  evaluation point via `--eval_scales`.
* Seeds are `0, 10, 20, 30, 40` for simulation. Results are namespaced by suite,
  mode, robot, task, variant, algorithm, encoder, seed and an optional
  `--run_tag`, under `benchmark_results/`, each with a `.metadata.json` sidecar.

## Reproducing the simulation experiments

### 1. Build the job matrix
```bash
uv run python scripts/build_paper_jobs.py --experiments configs/benchmark/paper_experiments.yaml
# -> artifacts/jobs/miracle_paper/{jobs.jsonl, manifest.json, stages/<stage>/jobs.jsonl}
```

| Stage | Jobs | What it trains |
|---|---|---|
| `miracle_feasibility` | 120 | PPO\*, LAPO\* on 4 tasks x 3 bodies, 5 seeds |
| `miracle_ifo` | 180 | LABCO, SMODICE, GAIFO on 4 tasks x 3 bodies, 5 seeds |
| `gym_diagnostics` | 50 | 10 methods on observation-only Gym Pendulum, 5 seeds (implementation check; the first run trains a SAC expert and caches its 40 demonstrations in `datasets/`) |
| `d4rl_diagnostics` | 150 | 10 methods on PointMaze-full, PointMaze-partial, PointMaze->AntMaze |
| `miracle_multi_task` | 75 | one policy per body over the 4 tasks |
| `miracle_multi_embodiment` | 100 | one policy per task over the 3 bodies |
| `miracle_full` | 25 | one joint policy over all 12 task-body pairs |

### 2. Run the jobs
On a SLURM cluster (copy and edit `configs/cluster/example.yaml`):
```bash
uv run python scripts/submit_paper_stage.py --stage miracle_ifo \
    --cluster_config configs/cluster/<site>.yaml --submit
```
The single-regime stages evaluate the full jitter ladder in the training loop.
The shared-policy stages write a policy snapshot at every evaluation point and are
evaluated offline on every covered task-body pair (`slurm/miracle_eval_checkpoints.sbatch`,
`scripts/eval_checkpoints.py`), with `--segments N` chaining 24 h segments through
`--resume_state`:
```bash
uv run python scripts/submit_paper_stage.py --stage miracle_full --segments 4 \
    --cluster_config configs/cluster/<site>.yaml --submit
JOBS_FILE=artifacts/jobs/miracle_paper/stages/miracle_full/jobs.jsonl \
    sbatch --array=0-24 slurm/miracle_eval_checkpoints.sbatch
```
A single job can be run locally, either from the matrix or directly:
```bash
uv run python scripts/run_job.py --jobs_file artifacts/jobs/miracle_paper/jobs.jsonl --job_index 0 \
    --eval_scales 0.25,0.5,1.0,1.5,2.0 --eval_extra_variants Demo
uv run python scripts/run_job.py --suite gym --env_name pendulum --algorithm GAIFO \
    --encoder direct_conditioning --seed 0
uv run python scripts/run_job.py --suite miracle --task FixColour --robot panda --mode single \
    --algorithm GAIFO --encoder attention_conditioning --seed 0 \
    --eval_scales 0.25,0.5,1.0,1.5,2.0 --eval_extra_variants Demo
```

### 3. Collect results
```bash
# single regime + D4RL diagnostics
cat artifacts/jobs/miracle_paper/stages/{miracle_feasibility,miracle_ifo,d4rl_diagnostics}/jobs.jsonl \
    > artifacts/jobs/miracle_paper/single_jobs.jsonl
uv run python scripts/collect_paper_results.py --protocol configs/benchmark/paper_experiments.yaml \
    --jobs_file artifacts/jobs/miracle_paper/single_jobs.jsonl --out_dir artifacts/results/miracle_paper
# shared-policy regimes (one output directory per regime)
for r in multi_task multi_embodiment full; do
  uv run python scripts/collect_paper_results.py --protocol configs/benchmark/paper_experiments.yaml \
      --jobs_file artifacts/jobs/miracle_paper/stages/miracle_$r/jobs.jsonl \
      --out_dir artifacts/results/miracle_paper/$r --band se
done
```
Each output directory holds `eval_points.csv` (every evaluation point), `runs.csv`
(per-run AUC, final and peak scores) and `cell_summary.csv`, plus figures.

### 4. Figures and tables
| Paper item | Script |
|---|---|
| D4RL diagnostic curves and table | `collect_paper_results.py` (`d4rl_diagnostic_curves.pdf`, `d4rl_diagnostic_table.tex`) |
| Single-regime Demo learning curves and per-pair AUC | `collect_paper_results.py` (`miracle_curve_grid_Demo.pdf`) |
| Aggregate table (Demo AUC, final, peak-final loss, AUC_lambda) | `make_paper_main_summary_table.py --runs artifacts/results/miracle_paper/runs.csv` |
| Cross-cell Spearman rank agreement, bootstrap and label-shuffle null | `make_paper_factorisation_analysis.py` |
| Dose-response grid over the TestJitter ladder | `collect_paper_results.py` (`miracle_dose_response_grid.pdf`) |
| Demo-vs-shift Spearman association, teaser panels | `make_teaser_panels.py`, `make_teaser_grid.py` |
| Object-interaction coverage (demonstrations vs random actions) | `make_paper_coverage_table.py` |
| Shared-policy regime comparison (bars + table) | `make_paper_regime_figure.py`, `make_paper_regime_table.py` with `--runs single=.../runs.csv --runs multi_task=.../multi_task/runs.csv ...` |
| Multi-task / multi-embodiment / joint curve grids | `make_paper_regime_curve_grids.py` |
| Regime statistics (floor cells, per-cell budgets, curves at fractions of the budget) | `make_paper_regime_stats.py --regime multi_task --regime multi_embodiment --regime full` |
| Physical results table | `make_physical_summary_table.py` (uses `make_movetoregion_tables.py`, `collect_real_eval_table.py`) |
| Per-seed physical outcomes | `make_real_seed_table.py` |
| MoveToCorner physical stress test | `make_movetocorner_table.py` |
| Simulated vs physical trajectories | `make_sim_real_trajectory_figure.py --paper --task MoveToRegion FixColour` |
| Reset-orientation sensitivity | `probe_reset_sensitivity.py` |
| Reset replay: recorded resets, fitted reset distribution, executed actions, one-step contact | `replay_physical_resets.py --mode replay/sampled/actreplay/onestep`, then `summarise_reset_replay.py` |
| Point-mass simulation calibration (open-loop simulation vs arm) | `check_sim_real_action_match.py --mode sim/real/diff` |

Figures are written to `artifacts/results/miracle_paper/figures/` and LaTeX
tables to `artifacts/results/miracle_paper/paper_tables/`.

## Physical experiments (MIRACLE-Real)

Hardware setup, fabrication and calibration are documented in the MIRACLE
repository (`real_world/arena_55cm/INSTRUCTIONS.md`, `scripts/real_world/`).
Policies are trained in the calibrated point-mass simulation (`pointmass`), whose
action interface (per-step delta on a persistent arena target) and pusher geometry
match the Franka attractor controller, and are deployed zero-shot.

1. **Train in the calibrated simulation** (3 seeds, 5 methods, per task). Stage A trains 200k
   steps on `Demo`; stage B continues each stage-A checkpoint for 200k steps under
   `TestJitter` with lambda = 0.1:
   ```bash
   TASK=FixColour STAGE=A sbatch --array=0-14 slurm/sim_proxy.sbatch
   TASK=FixColour STAGE=B sbatch --array=0-14 slurm/sim_proxy.sbatch
   ```
   (`scripts/run_sim_proxy.py` is the underlying entrypoint and also runs locally.)
2. **Stage the checkpoints for the rig**, with integrity checks (distinct stage-B
   weights, selection after the first update, selection variant):
   ```bash
   uv run python scripts/realworld_handoff/build_handoff.py   # -> checkpoints/handoff/ + MANIFEST.json
   ```
3. **Evaluate on the robot** with fixed weights, ten autonomous-reset trials per
   checkpoint, recording trajectories for the sim-real comparison:
   ```bash
   uv run python scripts/run_realworld.py --task FixColour --robot realrobot --algorithm GAIFO \
       --seed 0 --load_policy checkpoints/handoff/FixColour_GAIFO_Demo_seed0.best.pt \
       --eval_only --eval_tag Demo --num_evaluations 10 \
       --arm franka --camera zed --camera_serial <serial> --stereo \
       --expect_control_regime attractor
   ```
   Without `--arm`/`--camera` the same command runs against a mock arm for an
   offline check. `scripts/realworld_handoff/pack_results.sh` and
   `ingest_results.sh` move rig results into `benchmark_results/real_world/`.
4. **Tables and figures**: see the table above.

`tests/selftest_real_world_contract.py` checks, without hardware (mock arm, static
layout), the observation/action dimension contract of the real-world wrapper that
the algorithms depend on:
```bash
PYTHONPATH=../MIRACLE uv run python tests/selftest_real_world_contract.py
```

## Algorithm details

See [docs/ALGORITHMS.md](docs/ALGORITHMS.md) for each method's losses, update
schedule, sub-models and main hyperparameters.

## Citation

```bibtex
@article{younes2026miracle,
  title   = {MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift},
  author  = {Younes, Ali and Prasad, Vignesh and Tateo, Davide and Chalvatzaki, Georgia},
  journal = {arXiv preprint arXiv:2612.16936},
  year    = {2026}
}
```
