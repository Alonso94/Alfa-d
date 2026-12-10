#!/bin/bash
#SBATCH --job-name=alfa_miracle_feasibility
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=24:00:00
#SBATCH --output=slurm_output/%x/%A/output_%a.txt
#SBATCH --error=slurm_output/%x/%A/error_%a.txt

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p "slurm_output/${SLURM_JOB_NAME}/${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

JOB_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
JOBS_FILE="${JOBS_FILE:-artifacts/jobs/miracle_paper/stages/miracle_feasibility/jobs.jsonl}"

uv run --no-sync python scripts/run_job.py \
  --jobs_file "${JOBS_FILE}" \
  --job_index "${JOB_INDEX}" \
  --eval_scales "0.25,0.5,1.0,1.5,2.0" \
  --eval_extra_variants "Demo"
