#!/bin/bash -l
#SBATCH --job-name=s295
#SBATCH --partition=biomed_a100_gpu
#SBATCH --constraint=a100_80g
#SBATCH --exclude=arc-hpc-comp202
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/%u/crl-2/multiview-crl/out/burden_feasibility_20261102/logs/stage295_create_%x_%j.out
# Stage 295 on CREATE (rules in causal/stage295/NOTES.md on the PC; amendment of 21 Dec 22:20, the user: "Queue on
# CREATE"): the same runs as the Run:ai jobs (runai/job.sh), queued here as well because Run:ai's scheduler keeps
# stopping them. The frozen recipe with stage 76 B's flags on one of this stage's banks (LETTER: a10, a20, a40) at
# UNITS content units (8 or 10), seeds 6-15 side by side on one A100 with 3 CPU threads each, as stage 279's
# job.sbatch ran ten trainers. Only the bank differs from the recipe; the run names are Run:ai's.
# A seed is not trained here if its run is already finished here, or if stage295/done_elsewhere.txt names it (the
# PC's watcher writes there the runs that have finished on Run:ai). DRY=1 prints what would be trained (no GPU needed).
# job_extra.sbatch: job.sbatch for the one more dose the rules place (LETTER a63, sulcal x 0.63; 22 Dec). Only the
# banks it accepts differ.
set -uo pipefail
T=/scratch/users/$USER/crl-2/multiview-crl
D=out/burden_feasibility_20261102
export PATH=$HOME/.conda/envs/multiview-env/bin:$PATH
cd "$T" || exit 1
: "${LETTER:?LETTER is not set}" "${UNITS:?UNITS is not set}"
case "$LETTER" in a63) ;; *) echo "FAILED: unknown bank $LETTER"; exit 1 ;; esac
case "$UNITS" in 8 | 10) ;; *) echo "FAILED: unknown width $UNITS"; exit 1 ;; esac
BANK=$D/bank_causal_nofield_fixedpos_s295$LETTER
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${LETTER}_abl_codebatch_predict1_c${UNITS}_20k_a100
FLAGS="--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3 --patch-weight 0"
FLAGS="$FLAGS --content-units $UNITS --contrastive-loss-type infonce --predict-weight 1"
SKIP=$D/stage295/done_elsewhere.txt
todo=""
for seed in 6 7 8 9 10 11 12 13 14 15; do
    n=${P}_s$seed
    if grep -qx "$n" "$SKIP" 2> /dev/null; then echo "s$seed: finished on Run:ai, not trained here"; continue; fi
    if [ "$(tail -c 300 "$D/logs/$n.log" 2> /dev/null | tr -d '\0' | tail -1)" = DONE ]; then echo "s$seed: finished here before this job"; continue; fi
    todo="$todo $seed"
done
[ -n "$todo" ] || { echo "$(date '+%F %T') nothing left to train: bank $LETTER, $UNITS units"; exit 0; }
if [ "${DRY:-0}" = 1 ]; then
    for seed in $todo; do echo "+ THREADS=3 bash $D/runai_warm.sh ${P}_s$seed $BANK 20000 2000 $FLAGS --seed $seed"; done
    [ -s "$BANK/READY295.json" ] && echo "bank ready" || echo "NOTE: $BANK has no READY295.json yet"
    exit 0
fi
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$gpu" in *A100*) ;; *) echo "FAILED: the GPU is not an A100 (gate G1): $gpu"; exit 1 ;; esac
python -c "import torch; torch.ones(1, device='cuda'); print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))" \
    || { echo "FAILED: PyTorch cannot use the GPU of $(hostname)"; exit 1; }
[ -s "$BANK/READY295.json" ] || { echo "FAILED: $BANK has no READY295.json (create/copy_banks.sh writes it once the checksums match)"; exit 1; }
echo "$(date '+%F %T') START stage 295 job on $(hostname), CREATE job $SLURM_JOB_ID ($gpu): bank $LETTER, $UNITS units, seeds$todo"
for seed in $todo; do
    THREADS=3 bash $D/runai_warm.sh "${P}_s$seed" "$BANK" 20000 2000 $FLAGS --seed "$seed" &
done
wait
finished=0
for seed in $todo; do
    last=$(tail -c 300 "$D/logs/${P}_s$seed.log" | tr -d '\0' | tail -1)
    echo "s$seed: $last"
    [ "$last" = DONE ] && finished=$((finished + 1))
done
echo "$(date '+%F %T') END: $finished of $(wc -w <<< "$todo") runs finished"
