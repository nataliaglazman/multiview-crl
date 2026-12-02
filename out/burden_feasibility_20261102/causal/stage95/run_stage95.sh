#!/bin/bash
# Stage 95 (rules in HANDOFF.md section 6, written before any new result): the causal benchmark on every main-bank code
# of the frozen recipe at 8 and 10 units. No training; runs/ is only read.
#   1. stage 85's five 10-unit codes charted again at 8 units, saved (s95_ labels), checked against stage 85;
#   2. bundles for the ten charts (chart_bundles.py; stage 82's five rebuild exactly);
#   3. eval.causal.tabular_benchmark, linear (effects and discovery) and rbf (effects only), on 35 codes;
#   4. summary.py: R1-R3.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage95
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
# One heavy job at a time on the PC: wait (at most 2 hours) while another scoring or chart runs.
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py' > /dev/null; do
    if [ "$waited" -ge 120 ]; then echo "$(date +%H:%M) still busy after 2 hours; going on"; break; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another job is running on the PC; waiting"; fi
    sleep 120
    waited=$((waited + 2))
done
mkdir -p "$S/bundles"

echo "$(date +%H:%M) 1. stage 85's five codes charted again at 8 units"
runs=()
for s in 36 37 38 39 40; do runs+=("s95_c10_acb_s$s=${P}c10_20k_a100_s$s"); done
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 "$PY" "$D/chart_check.py" "$S/charts.json" \
    --units 8 --certificate --save --runs "${runs[@]}" > "$S/charts.txt" 2>&1
"$PY" "$S/summary.py" check-charts "$S/charts.json" "$D/causal/stage85/chart_c10_acb_u8.json" | tee "$S/check.txt"

echo "$(date +%H:%M) 2. bundles"
triples=()
for s in 42 2 3 4 5; do
    parent=$D/causal/${P}c10_20k$([ "$s" = 42 ] || echo "_s$s").npz
    triples+=("c8_s$s=$D/causal/stage82/charts/c10_s${s}_u8.npz=$parent")
done
for s in 36 37 38 39 40; do
    triples+=("c8_s$s=$D/causal/stage82/charts/s95_c10_acb_s${s}_u8.npz=$D/causal/${P}c10_20k_a100_s$s.npz")
done
"$PY" "$S/chart_bundles.py" "$S/bundles" "${triples[@]}" > "$S/bundles.txt"
for s in 42 2 3 4 5; do
    "$PY" "$S/chart_bundles.py" --compare "$S/bundles/c8_s$s.npz" "$D/causal/stage82/bundles/chart8_c10_s$s.npz" \
        | grep -q '^{"causal_adj": 0.0, "emb_view1": 0.0, "emb_view2": 0.0, "z_content": 0.0, "z_own": 0.0}$' \
        || { echo "c8_s$s does not rebuild stage 82's bundle"; exit 1; }
done
B=()
for s in 42 2 3 4 5; do B+=("p10_s$s=$D/causal/${P}c10_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done
for s in 36 37 38 39 40; do B+=("p10_s$s=$D/causal/${P}c10_20k_a100_s$s.npz"); done
for s in 42 2 3 4 5 36 37 38 39 40; do B+=("c8_s$s=$S/bundles/c8_s$s.npz"); done
for s in 42 2 3 4 5; do B+=("m8_s$s=$D/causal/${P}c8_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done
for s in 6 7 8 9 10 11 12 13 14 15; do B+=("m8_s$s=$D/causal/${P}c8_20k_a100_s$s.npz"); done
for b in "${B[@]}"; do [ -f "${b#*=}" ] || { echo "missing ${b#*=}"; exit 1; }; done

echo "$(date +%H:%M) 3. tabular benchmark, linear"
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --bundles "${B[@]}" --out "$S/tabular.json" \
    --tables-dir "$S/tables" > "$S/tabular.txt" 2>&1
echo "$(date +%H:%M) 3. tabular benchmark, rbf"
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --bundles "${B[@]}" \
    --out "$S/tabular_rbf.json" > "$S/tabular_rbf.txt" 2>&1

echo "$(date +%H:%M) 4. summary"
"$PY" "$S/summary.py" summary "$S/tabular.json" "$S/tabular_rbf.json" | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 95 done"
