#!/bin/bash
#SBATCH --job-name=alfa_d4rl_diagnostics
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
JOBS_FILE="${JOBS_FILE:-artifacts/jobs/miracle_paper/stages/d4rl_diagnostics/jobs.jsonl}"
RUN_TAG="${RUN_TAG:-}"

RUN_TAG_ARGS=()
if [ -n "${RUN_TAG}" ]; then
  RUN_TAG_ARGS=(--run_tag "${RUN_TAG}")
fi

uv run python scripts/run_job.py \
  --jobs_file "${JOBS_FILE}" \
  --job_index "${JOB_INDEX}" \
  "${RUN_TAG_ARGS[@]}"
