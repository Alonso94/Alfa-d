#!/bin/bash
#SBATCH --job-name=alfa_miracle_multi_embodiment
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=slurm_output/%x/%A/output_%a.txt
#SBATCH --error=slurm_output/%x/%A/error_%a.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "slurm_output/${SLURM_JOB_NAME}/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

JOB_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
JOBS_FILE="${JOBS_FILE:-artifacts/jobs/miracle_paper/stages/miracle_multi_embodiment/jobs.jsonl}"
JOB_ID="$(sed -n "$((JOB_INDEX + 1))p" "${JOBS_FILE}" | uv run --no-sync python -c "import json,sys; print(json.load(sys.stdin)['job_id'])")"
# Per-eval-point policy snapshots, consumed by the offline dose-response evaluation
# (slurm/miracle_eval_checkpoints.sbatch). Point SNAPSHOT_ROOT at backed-up storage.
SNAPSHOT_DIR="${SNAPSHOT_ROOT:-checkpoints/snapshots}/miracle_multi_embodiment/${JOB_ID}"
# Full training state for 24 h chain segments (submit_paper_stage.py --segments N),
# rewritten every eval point.
RESUME_STATE="${RESUME_ROOT:-checkpoints/resume}/miracle_multi_embodiment/${JOB_ID}.pt"

# Multi-cell regimes split eval from training: the full dose-response grid over every
# robot x task costs more env steps than training, so it runs offline on the per-eval
# snapshots (slurm/miracle_eval_checkpoints.sbatch, canonical results path). In-loop
# eval keeps only Demo + the smallest jitter scale -- the checkpoint-selection variant
# (select_checkpoint_variant) -- under its own run_tag so the two never overwrite.
uv run --no-sync python scripts/run_job.py \
  --jobs_file "${JOBS_FILE}" \
  --job_index "${JOB_INDEX}" \
  --eval_scales "0.25" \
  --eval_extra_variants "Demo" \
  --run_tag train_inloop \
  --snapshot_dir "${SNAPSHOT_DIR}" \
  --resume_state "${RESUME_STATE}"
