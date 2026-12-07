#!/bin/bash
# Stage 131 inside one Run:ai A100, one seed (rules in HANDOFF section 6, written 4 Dec about 17:29, before any result):
# stage 90 C's recipe (20 units, 20,000 steps) on the 2 mm bank adni/bank_n4_96, with --jitter 3 (6 mm, as 2 voxels
# at 3 mm), with the checkout's tracked warm.py. Then its code and the same seed's 3 mm code (stage 90 C's run) are
# exported with stage90/adni_width.py into adni/stage131/exports/. The last job to finish, once at least 2 of the
# 3 seeds are exported and the others have finished or failed, scores every export with score_codes.py (stage 105's
# adni_anchors.score). Exports stay on the cluster; only score.json and the logs are meant to leave it.
#   bash out/burden_feasibility_20261102/stage131/job.sh SEED       (or: job.sh score, to score what is exported)
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage131
SEED=$1
SEEDS="42 1 2"
P2=adni_n4_96_codebatch_predict1_c20_20k_j3
P3=adni_codebatch_predict1_c20_20k
RECIPE=(--pool tail --t1key t1 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 20)
export PYTHONPATH=$D/stage131:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
mkdir -p "$O/logs" "$O/exports" "$A/runs" "$A/logs"
finished() { grep -qE '^(TEST|DONE)' "$A/logs/${P2}_s$1.log" 2> /dev/null; }
exported() { [ -f "$O/EXPORTED_s$1" ]; }  # written once both of its exports are complete
failed() { grep -q 'Traceback' "$A/logs/${P2}_s$1.log" 2> /dev/null || [ -f "$O/FAILED_s$1" ]; }

train_and_export() {  # every step checked explicitly: set -e does not apply inside an if condition
    local name=${P2}_s$SEED
    threads 8
    if finished "$SEED"; then
        echo "$name is already done"
    else
        rm -rf "${A:?}/runs/$name"
        echo "$(date '+%F %T') $name: warm.py $A/bank_n4_96 cold 20000 2000 ${RECIPE[*]} --seed $SEED" > "$A/logs/$name.log"
        python "$D/warm.py" "$A/bank_n4_96" "$A/runs/$name" cold 20000 2000 "${RECIPE[@]}" --seed "$SEED" \
            >> "$A/logs/$name.log" 2>&1 || true
    fi
    finished "$SEED" || { echo "$name did not finish: $(tail -2 "$A/logs/$name.log")"; return 1; }
    echo "$(date '+%F %T') trained"
    python "$D/stage90/adni_width.py" export "$O/exports" "$A/runs/$name" "$A/runs/${P3}_s$SEED" \
        > "$O/logs/export_s$SEED.log" 2>&1 || { echo "export failed: $(tail -3 "$O/logs/export_s$SEED.log")"; return 1; }
    grep '^EXPORT\|^reuse' "$O/logs/export_s$SEED.log"
    echo "$(date '+%F %T') exported"
}

status=0
if [ "$SEED" != score ]; then
    echo "$(date '+%F %T') stage 131 seed $SEED on $(hostname): ${P2}_s$SEED"
    if train_and_export; then touch "$O/EXPORTED_s$SEED"; else touch "$O/FAILED_s$SEED"; status=1; fi
    for s in $SEEDS; do  # the others must be exported or failed before anyone scores: the last job to end scores
        exported "$s" || failed "$s" || { echo "seed $s is still running; it scores"; exit "$status"; }
    done
fi

exec 9> "$O/score.lock"
flock -n 9 || { echo "another job is scoring"; exit "$status"; }
[ -f "$O/DONE" ] && { echo "already scored"; exit "$status"; }
codes=()
for s in $SEEDS; do
    if exported "$s"; then
        codes+=("2mm_s$s=$O/exports/${P2}_s$s.npz" "${P3}_s$s=$O/exports/${P3}_s$s.npz")
    fi
done
[ "${#codes[@]}" -ge 4 ] || { echo "fewer than 2 of 3 seeds exported: not scored"; exit 1; }
echo "$(date '+%F %T') scoring $(( ${#codes[@]} / 2 )) seeds"
threads 16
python "$D/stage131/score_codes.py" "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" > "$O/logs/score.log" 2>&1
grep -E '^panel_check|^SCORE' "$O/logs/score.log"
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 131 DONE"
exit "$status"
