#!/bin/bash -l
#SBATCH --job-name=s259-c
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --exclude=arc-hpc-comp202
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/users/%u/crl-2/multiview-crl/out/burden_feasibility_20261102/logs/stage259_create_%j.out
# Stage 259 on CREATE: the follow-up to create_job.sbatch, for what its 48 hours leave undone (or if it dies). Submitted
# with --dependency=afterany:<that job>, so the two never train at the same time. No hand-over gate: it goes on with
# the seeds that were handed over to CREATE (the go files that job used), each from its last finished block.
# The same job name, so the watcher on the PC sees it in the queue.
set -uo pipefail
T=/scratch/users/$USER/crl-2/multiview-crl
D=out/burden_feasibility_20261102
export PATH=$HOME/.conda/envs/multiview-env/bin:$PATH
cd "$T" || exit 1
echo "$(date '+%F %T') follow-up job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
SEEDS=$(cat "$D"/stage259/go_c.used_* 2> /dev/null | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -nu | tr '\n' ' ')
[ -n "$SEEDS" ] || { echo "no seed was handed over to CREATE: nothing to do"; exit 1; }
if squeue -h -u "$USER" -n s259-c -t RUNNING -o %i | grep -vqx "$SLURM_JOB_ID"; then
    echo "another stage 259 job is running: ending, so that no seed trains twice"
    exit 1
fi
export END_EPOCH=$(($(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF == 4) print $1 * 86400 + $2 * 3600 + $3 * 60 + $4; else if (NF == 3) print $1 * 3600 + $2 * 60 + $3; else print $1 * 60 + $2 }')))
echo "$(date '+%F %T') seeds $SEEDS; the job's time ends at $(date -d @"$END_EPOCH" '+%F %T')"
bash $D/stage259/job_create.sh $SEEDS >> "$D/logs/stage259_c.log" 2>&1
echo "$(date '+%F %T') job $SLURM_JOB_ID ended: $(tail -1 "$D/logs/stage259_c.log")"
