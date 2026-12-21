#!/bin/bash
# Run one branch inside Run:ai. Existing stage 267 checkpoints are read-only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage280
ARM=${1:?H (head), C (convolutions), F (full)}
SEED=${2:?42, 1 or 2}
case "$ARM" in H|C|F) ;; *) exit 2;; esac
case "$SEED" in 42|1|2) ;; *) exit 2;; esac
BASE=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$SEED
SOURCE=$A/runs/$BASE/model_06000.pt
RUN=stage280_${ARM}_s${SEED}
test -f "$SOURCE" && test -f "$A/runs/$BASE/report.json"
WARM_SHA=4ff7ebeb8fca9110c27a89e6234adbc1bb1ed5b9816e8541fc37def37036f6c3
FREEZE_SHA=6d2a1de6c56b8245303368207b60216be922c205aaec8a5e55e58d77ac6e7688
test "$(sha256sum "$D/stage280/warm.py" | cut -d' ' -f1)" = "$WARM_SHA"
test "$(sha256sum "$D/stage280/freeze280.py" | cut -d' ' -f1)" = "$FREEZE_SHA"
if [ -e "$O/DONE_${ARM}_s$SEED" ]; then echo "$RUN already done"; exit 0; fi
# Avoid clobbering incomplete or previous runs. Retry after inspection under a new path.
test ! -e "$A/runs/$RUN" && test ! -e "$O/exports/${RUN}_step20k.npz"
COMMON=(--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0
  --contrastive-loss-type infonce --predict-weight 0 --content-units 512
  --code-batches 500 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual)
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8
export PYTHONPATH=$D/stage280:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
echo "gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python "$D/stage280/warm.py" "$A/bank_n4_96" "$A/runs/$RUN" cold 20000 2000 "${COMMON[@]}" \
    --seed "$SEED" --branch-from "$SOURCE" --freeze-part "$ARM" \
    > "$O/logs/$RUN.log" 2>&1
grep -q '^DONE$' "$O/logs/$RUN.log"
# The architecture is unchanged, so use the already validated stage 228 export.
export PYTHONPATH=$D/stage228:$D/stage90:$D:out/regional_pilot_20261028/shim:.
test "$(sha256sum "$D/stage228/export228.py" | cut -c1-12)" = e39d2e2c8bc3
test "$(sha256sum "$D/stage228/warm.py" | cut -c1-12)" = 9a37181e57fe
for step in 10000 20000; do
    dest=$A/runs/${RUN}_step$((step / 1000))k
    mkdir "$dest"
    ln -s "$(realpath "$A/runs/$RUN/report.json")" "$dest/report.json"
    ln -s "$(realpath "$A/runs/$RUN/model_$(printf %05d "$step").pt")" "$dest/model.pt"
    python "$D/stage228/export228.py" "$O/exports" "$dest" >> "$O/logs/${RUN}_export.log" 2>&1
    test -s "$O/exports/$(basename "$dest").npz"
done
echo DONE > "$O/DONE_${ARM}_s$SEED"
