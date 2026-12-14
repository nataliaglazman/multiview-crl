#!/bin/bash
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
# Stage 157 step 3 on CREATE (rules in HANDOFF section 6): one link of a seed's chain, or the smoke run. Runs
# job_s157c.sh unchanged inside the stage folder ROOT (laid out as Run:ai's checkout by transfer_s157.sh), with
# multiview-env's Python first on the PATH. The job's log is appended to, so a chain's links share it.
#   sbatch slurm_s157c.sh ROOT SEED|smoke
set -euo pipefail
ROOT=$1
WHAT=$2
export PATH=/users/k24058220/.conda/envs/multiview-env/bin:$PATH
# The user's choice of 8 Dec after the first smoke run (92% on nvidia-smi, 50.7 GiB allocated by torch): only how the
# caching allocator maps GPU memory changes, not what is computed.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
D=out/burden_feasibility_20261102
mkdir -p "$D/adni/logs"
echo "$(date '+%F %T') slurm job ${SLURM_JOB_ID:-?} on $(hostname): $WHAT; PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF" \
    >> "$D/adni/logs/stage157c_$WHAT.log"
bash "$D/stage157/job_s157c.sh" "$WHAT" >> "$D/adni/logs/stage157c_$WHAT.log" 2>&1
