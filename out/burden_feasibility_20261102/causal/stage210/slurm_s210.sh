#!/bin/bash
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
# Stage 210 on CREATE (rules in causal/stage210/NOTES.md): one link of a seed's chain. Runs job_s210.sh inside stage
# 157's stage folder ROOT (laid out as Run:ai's checkout), with multiview-env's Python first on the PATH. The job's log
# is appended to, so a chain's links share it. Stage 157's slurm_s157c.sh with the names changed.
#   sbatch slurm_s210.sh ROOT SEED
set -euo pipefail
ROOT=$1
SEED=$2
export PATH=/users/k24058220/.conda/envs/multiview-env/bin:$PATH
# Stage 157's setting (the user's choice of 8 Dec): only how the caching allocator maps GPU memory changes.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
D=out/burden_feasibility_20261102
mkdir -p "$D/adni/logs"
echo "$(date '+%F %T') slurm job ${SLURM_JOB_ID:-?} on $(hostname): seed $SEED; PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF" \
    >> "$D/adni/logs/stage210_s$SEED.log"
bash "$D/stage210/job_s210.sh" "$SEED" >> "$D/adni/logs/stage210_s$SEED.log" 2>&1
