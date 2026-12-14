#!/bin/bash
# Stage 167: score.py end to end on the two smoke runs (one seed each, 200 steps; their step-100 models stand in for
# step 20,000; no verdict can be read). Checks that every export kind, the components (64 and the matched 8), the
# widths, the described part and the rules' text run; the numbers mean nothing this early.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage167
O=$S/smoke
E=$O/exports
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
GEO=$D/causal/stage151/parcels.npz
mkdir -p $E
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for pair in "a:a_s166:model_100.pt" "b:b_s166:model_100.pt"; do
    IFS=: read -r arm run kept <<< "$pair"
    for kind in trained at20000 untrained shifttag2; do
        case $kind in
            trained) args=() ;;
            at20000) args=(--checkpoint $kept) ;;
            untrained) args=(--untrained) ;;
            shifttag2) args=(--shift-tag 2) ;;
        esac
        out=$E/${arm}_s166_$kind.npz
        [ -f "$out" ] || $PY $S/parcel_warm.py export $O/$run "$out" "${args[@]}" --parcels $GEO --device cuda 2>&1 | tail -1
    done
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date '+%F %T') scoring the smoke"
nice -n 10 $PY $S/score.py score $O/score_smoke.json $E --seeds 166 --jobs 6 --runs $O/none || { echo "scoring failed"; exit 1; }
$PY $S/score.py rules $O/score_smoke.json --summary $O/rules_smoke.txt || { echo "the rules step failed"; exit 1; }
echo "$(date '+%F %T') SCORE SMOKE DONE"
