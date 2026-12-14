#!/bin/bash
# Stage 202 training (rules in causal/stage202/NOTES.md, written 14 Dec about 08:37, before any of its runs): one seed of
# stage 131's 2 mm 20-unit recipe with the global InfoNCE's temperature cycling (--tau-cycle 4000: 1.0 down to 0.1 and
# back every 4,000 steps, Kukleva et al. 2023), then its export. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage202/job_s202.sh SEED
# Trains with this stage's copy of warm.py (stage202/warm.py: stage 201's copy with the flag; submit_s202.sh checks it)
# and keeps a checkpoint every 2,000 steps. The export runs stage90/adni_width.py (04369a9e05ec) with the copy first on
# the path, so it is imported as warm.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
SEED=${1:?usage: job_s202.sh SEED}
case " 42 1 2 " in *" $SEED "*) ;; *) echo "unsupported seed: $SEED"; exit 2 ;; esac
COMMON=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints --tau-cycle 4000)
RUN=adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s$SEED
O=$A/stage202
export PYTHONPATH=$D/stage202:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
if [ -e "$A/runs/$RUN" ] || [ -e "$O/exports/$RUN.npz" ]; then echo "$RUN already exists; refusing to overwrite"; exit 1; fi
echo "$(date '+%F %T') stage 202 seed $SEED on $(hostname): $RUN; warm.py copy $(sha256sum $D/stage202/warm.py | cut -c1-12)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "$(date '+%F %T') stage202/warm.py $A/bank_n4_96 cold 20000 2000 ${COMMON[*]} --seed $SEED" > "$A/logs/$RUN.log"
python "$D/stage202/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" --seed "$SEED" \
    >> "$A/logs/$RUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$A/logs/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
python -c "import warm; assert warm.__file__.endswith('/stage202/warm.py'), warm.__file__; print('export imports', warm.__file__)"
python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$RUN" > "$O/logs/export_s$SEED.log" 2>&1
test -f "$O/exports/$RUN.npz" || { echo "missing export: $O/exports/$RUN.npz"; exit 1; }
echo DONE > "$O/DONE_s$SEED"
echo "$(date '+%F %T') stage 202 seed $SEED DONE"
