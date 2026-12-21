#!/bin/bash -l
#SBATCH --job-name=s285
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --exclude=arc-hpc-comp202
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=166-170
#SBATCH --output=/scratch/users/%u/crl-2/multiview-crl/out/burden_feasibility_20261102/logs/stage285_%a_%A.out
# Stage 285 on CREATE (rules in causal/stage285/NOTES.md on the PC, 21 Dec): stage 275 with --code-neighbours 1999 (random
# batches). Stage 275 was: stage 171's untied arm at one seed (the
# array index) with --no-residual: stage 172's B80 settings (per-parcel batches, GEO16, 8 units, tail readout),
# 40,000 steps, records every 2,000, the step-20,000 model kept, through runai_warm.sh (a finished run is left alone).
# STEPS (default 40000) and NAME_TAG (default empty) let a short test job use the same script.
set -uo pipefail
T=/scratch/users/$USER/crl-2/multiview-crl
D=out/burden_feasibility_20261102
export PATH=$HOME/.conda/envs/multiview-env/bin:$PATH
cd "$T" || exit 1
seed=$SLURM_ARRAY_TASK_ID
echo "$(date '+%F %T') job $SLURM_JOB_ID seed $seed on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100${NAME_TAG:-}
WARM=stage275/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_fixedpos "${STEPS:-40000}" 2000 \
    --seed "$seed" --parcels $D/stage275/geo_parcels151.npz --key geometric --keep-step 20000 --parcel-batches --untied \
    --no-residual --code-neighbours 1999 --device cuda
echo "$(date '+%F %T') seed $seed: $(tail -1 "$D/logs/${P}_s$seed.log")"
