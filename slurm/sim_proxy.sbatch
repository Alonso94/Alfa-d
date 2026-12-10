#!/bin/bash
# Point-mass sim-proxy training for the physical experiments (paper protocol).
# Wraps scripts/run_sim_proxy.py. One array task per (algorithm, seed) pair:
# index -> algo = idx / n_seeds, seed = idx % n_seeds; submit with
# --array=0-(n_algos*n_seeds-1).
#
#   TASK    MoveToRegion | FixColour | MoveToCorner      (default MoveToRegion)
#   STAGE   A = 200k steps on the nominal Demo distribution, from scratch
#           B = warm-start from the Stage A checkpoint and continue for 200k steps
#               under TestJitter with lambda = 0.1 (policy learning rate x 0.3)
#   ALGOS   space-separated algorithms (default "PPO LAPO LABCO SMODICE GAIFO")
#   SEEDS   space-separated seeds (default "0 1 2")
#
# Both stages score Demo, the TestJitter ladder {0.1, 0.25, 1.0} and the
# RealResetJitter reset distribution at every eval point, and keep the checkpoint
# that is best on RealResetJitter. Checkpoints land in
#   checkpoints/sim_proxy/<task>_<algo>_{Demo,jitter}_seed<seed>.{best,final}.pt
# which scripts/realworld_handoff/build_handoff.py collects for the robot.
#SBATCH --job-name=alfa_sim_proxy
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --output=slurm_output/%x/%A/output_%a.txt
#SBATCH --error=slurm_output/%x/%A/error_%a.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "slurm_output/${SLURM_JOB_NAME}/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

read -r -a ALGO_ARR <<< "${ALGOS:-PPO LAPO LABCO SMODICE GAIFO}"
read -r -a SEED_ARR <<< "${SEEDS:-0 1 2}"
N_SEEDS="${#SEED_ARR[@]}"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
ALGO="${ALGO_ARR[$((IDX / N_SEEDS))]}"
SEED="${SEED_ARR[$((IDX % N_SEEDS))]}"
TASK="${TASK:-MoveToRegion}"
STAGE="${STAGE:-A}"

ARGS=(--task "${TASK}" --algorithm "${ALGO}" --seed "${SEED}"
      --interaction_budget 200000
      --eval_scales "0,0.1,0.25,1.0"
      --eval_extra_variants RealResetJitter
      --select_variant RealResetJitter)
# LABCO's inverse model needs more random-action coverage at this budget.
if [ "${ALGO}" = "LABCO" ]; then
  ARGS+=(--pre_training_transitions 20000)
fi

case "${STAGE}" in
  A)
    ARGS+=(--train_variant Demo --stage Demo)
    ;;
  B)
    CKPT="checkpoints/sim_proxy/${TASK}_${ALGO}_Demo_seed${SEED}.best.pt"
    if [ ! -f "${CKPT}" ]; then
      echo "ERROR: Stage A checkpoint not found: ${CKPT}" >&2
      exit 1
    fi
    # TestJitter_s0.1 is registered by --eval_scales above.
    ARGS+=(--train_variant TestJitter_s0.1 --stage jitter
           --load_policy "${CKPT}" --lr_scale 0.3)
    ;;
  *)
    echo "ERROR: STAGE must be A or B" >&2
    exit 1
    ;;
esac

echo "sim proxy: stage=${STAGE} ${ALGO} seed=${SEED} task=${TASK}"
uv run --no-sync python scripts/run_sim_proxy.py "${ARGS[@]}"
