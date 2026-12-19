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
# Stage 259 on CREATE (19 Dec; rules in causal/stage259/NOTES.md on the PC). One A100; arc-hpc-comp202 is left out
# because PyTorch could not use its free GPU on 19 Dec. Order:
# 1. the GPU must work;
# 2. preflight (PREFLIGHT="5 10": that many trainers side by side for 200 steps; skipped when empty);
# 3. the hand-over gate: writes stage259/started_c and waits up to GATE_MINUTES for stage259/go_c, which the PC writes
#    once the Run:ai jobs of those seeds are suspended and their finished blocks are here; go_c holds the seeds.
#    Without it the job ends and trains nothing, so no seed ever trains in two places;
# 4. the chains (job_create.sh), each seed from its last finished block.
set -uo pipefail
T=/scratch/users/$USER/crl-2/multiview-crl
D=out/burden_feasibility_20261102
export PATH=$HOME/.conda/envs/multiview-env/bin:$PATH
cd "$T" || exit 1
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
for n in ${PREFLIGHT:-}; do
    bash $D/stage259/preflight.sh "$n" 2>&1 | tee -a "$D/stage259/preflight_c.txt"
done
date '+%F %T' > "$D/stage259/started_c"
for _ in $(seq 1 $((${GATE_MINUTES:-60} * 6))); do
    [ -s "$D/stage259/go_c" ] && break
    sleep 10
done
if [ ! -s "$D/stage259/go_c" ]; then
    echo "$(date '+%F %T') no go from the PC within ${GATE_MINUTES:-60} minutes: ending without training"
    rm -f "$D/stage259/started_c"
    exit 1
fi
SEEDS=$(cat "$D/stage259/go_c")
mv "$D/stage259/go_c" "$D/stage259/go_c.used_$SLURM_JOB_ID"
rm -f "$D/stage259/started_c"
export END_EPOCH=$(($(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF == 4) print $1 * 86400 + $2 * 3600 + $3 * 60 + $4; else if (NF == 3) print $1 * 3600 + $2 * 60 + $3; else print $1 * 60 + $2 }')))
echo "$(date '+%F %T') go: seeds $SEEDS; the job's time ends at $(date -d @"$END_EPOCH" '+%F %T')"
bash $D/stage259/job_create.sh $SEEDS >> "$D/logs/stage259_c.log" 2>&1
echo "$(date '+%F %T') job $SLURM_JOB_ID ended: $(tail -1 "$D/logs/stage259_c.log")"
