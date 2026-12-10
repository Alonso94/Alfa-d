#!/bin/bash
#SBATCH --job-name=alfa_miracle_eval_ckpt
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

# Same array indexing as the training stage: submit with JOBS_FILE pointing at that
# stage's jobs.jsonl and --dependency=afterany:<training array>. Resumable, so a task
# that hits the time limit is resubmitted and continues from its last snapshot.
JOB_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
: "${JOBS_FILE:?set JOBS_FILE to the training stage jobs.jsonl}"
STAGE_NAME="$(basename "$(dirname "${JOBS_FILE}")")"
JOB_ID="$(sed -n "$((JOB_INDEX + 1))p" "${JOBS_FILE}" | uv run --no-sync python -c "import json,sys; print(json.load(sys.stdin)['job_id'])")"

# Dose-response set identical to miracle_ifo.sbatch / miracle_feasibility.sbatch.
uv run --no-sync python scripts/eval_checkpoints.py \
  --jobs_file "${JOBS_FILE}" \
  --job_index "${JOB_INDEX}" \
  --snapshot_dir "${SNAPSHOT_ROOT:-checkpoints/snapshots}/${STAGE_NAME}/${JOB_ID}" \
  --eval_scales "0.25,0.5,1.0,1.5,2.0" \
  --eval_extra_variants "Demo"
