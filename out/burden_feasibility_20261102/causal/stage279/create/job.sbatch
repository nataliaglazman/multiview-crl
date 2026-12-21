#!/bin/bash -l
#SBATCH --job-name=s279
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --exclude=arc-hpc-comp202
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/crl-2/multiview-crl/out/burden_feasibility_20261102/logs/stage279_%x_%j.out
# Stage 279 on CREATE (rules in causal/stage279/NOTES.md on the PC): the frozen recipe with stage 76 B's flags on one
# of this stage's banks (LETTER: s1, s2, t or v; m is the main bank itself, the same-cluster reference of amendment A2)
# at UNITS content units (8 or 10), seeds 6-15 side by side on one A100
# with 3 CPU threads each, as stages 250 and 259 ran ten trainers. Only the bank differs from the recipe
# (amendment A1). Each run goes through runai_warm.sh with the tracked warm.py; a finished run is left alone.
# SEEDS, STEPS, EVERY and NAME_TAG are for the short test job only (NAME_TAG keeps its names apart from the real runs).
set -uo pipefail
T=/scratch/users/$USER/crl-2/multiview-crl
D=out/burden_feasibility_20261102
export PATH=$HOME/.conda/envs/multiview-env/bin:$PATH
cd "$T" || exit 1
: "${LETTER:?LETTER is not set}" "${UNITS:?UNITS is not set}"
BANK=$D/bank_causal_nofield_fixedpos_s279$LETTER
[ "$LETTER" = m ] && BANK=$D/bank_causal_nofield_fixedpos
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s279${LETTER}_abl_codebatch_predict1_c${UNITS}_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units $UNITS --contrastive-loss-type infonce --predict-weight 1"
SEEDS=${SEEDS:-6 7 8 9 10 11 12 13 14 15}
echo "$(date '+%F %T') job $SLURM_JOB_ID bank $LETTER, $UNITS units, seeds $SEEDS on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
if [ "$LETTER" = m ]; then
    for f in train_t1_04 train_flair train_t1_04_res train_flair_res test_t1_04 test_flair test_t1_04_res test_flair_res; do
        [ -s "$BANK/$f.npy" ] || { echo "FAILED: the main bank has no $f.npy here"; exit 1; }
    done
else
    [ -s "$BANK/READY279.json" ] || { echo "FAILED: $BANK has no READY279.json (copy_banks.sh writes it once the checksums match)"; exit 1; }
fi
for seed in $SEEDS; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed${NAME_TAG:-}" "$BANK" "${STEPS:-20000}" "${EVERY:-2000}" $FLAGS --seed "$seed" &
done
wait
finished=0
for seed in $SEEDS; do
    last=$(tail -c 300 "$D/logs/${P}_s$seed${NAME_TAG:-}.log" | tr -d '\0' | tail -1)
    echo "s$seed: $last"
    [ "$last" = DONE ] && finished=$((finished + 1))
done
echo "$(date '+%F %T') job $SLURM_JOB_ID ended: $finished of $(wc -w <<< "$SEEDS") runs finished"
