#!/bin/bash
# Stage 96 (rules in HANDOFF.md section 6, written before any result). No training; runs/ is only read.
#   1. stage 85's five 10-unit codes charted again at 7 units, and stage 87's four holding 10-unit codes at 8 units
#      (chart_check.py --save, s96_ labels), each checked against its stage;
#   2. A: the hold rule's measures read by ridge and by kernel ridge on every chart at |C| and the controls;
#   3. B: stage 95's 35 bundles through the tabular benchmark with --decoder rbf;
#   4. the summary against A1-A3 and B1.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage96
C=$D/causal/stage82/charts
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
Q=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_
# One heavy job at a time on the PC: wait (at most 2 hours) while another scoring or chart runs.
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py' > /dev/null; do
    if [ "$waited" -ge 120 ]; then echo "$(date +%H:%M) still busy after 2 hours; going on"; break; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another job is running on the PC; waiting"; fi
    sleep 120
    waited=$((waited + 2))
done

echo "$(date +%H:%M) 1. charts again: stage 85's at 7 units and stage 87's at 8, two processes"
main=() quarter=()
for s in 36 37 38 39 40; do main+=("s96_c10_acb_s$s=${P}c10_20k_a100_s$s"); done
for s in 56 60 61 63; do quarter+=("s96_c10_scb_s$s=${Q}c10_20k_a100_s$s"); done
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 "$PY" "$D/chart_check.py" "$S/charts_c10_acb_u7.json" \
    --units 7 --certificate --save --runs "${main[@]}" > "$S/charts_c10_acb_u7.txt" 2>&1 &
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 nice -n 10 "$PY" "$D/chart_check.py" "$S/charts_c10_scb_u8.json" \
    --units 8 --certificate --save --runs "${quarter[@]}" > "$S/charts_c10_scb_u8.txt" 2>&1 &
wait
{
    "$PY" "$S/nonlinear_complete.py" check "$S/charts_c10_acb_u7.json" "$D/causal/stage85/chart_c10_acb_u7.json"
    "$PY" "$S/nonlinear_complete.py" check "$S/charts_c10_scb_u8.json" "$D/causal/stage87/chart_c10_scb_u8.json"
} | tee "$S/check.txt"
grep -q "FAILS" "$S/check.txt" && { echo "a re-chart does not repeat its stage; stopping"; exit 1; }

echo "$(date +%H:%M) 2. A: ridge and kernel readouts"
codes=()
for s in 42 2 3 5; do codes+=("cm_s$s=$C/c10to7_s${s}_u7.npz"); done
for s in 36 37 38 39 40; do codes+=("cm_s$s=$C/s96_c10_acb_s${s}_u7.npz"); done
for s in 57 58 59 60 63; do codes+=("cq92_s$s=$C/u8_c11_scb_s${s}_u8.npz"); done
for s in 56 60 61 63; do codes+=("cq87_s$s=$C/s96_c10_scb_s${s}_u8.npz"); done
for s in 2 3 5; do codes+=("th_s$s=$D/causal/${P}c8_20k_s$s.npz"); done
for s in 6 10 11 12 13; do codes+=("th_s$s=$D/causal/${P}c8_20k_a100_s$s.npz"); done
codes+=("tf_s42=$D/causal/${P}c8_20k.npz" "tf_s4=$D/causal/${P}c8_20k_s4.npz")
for s in 7 8 9 14 15; do codes+=("tf_s$s=$D/causal/${P}c8_20k_a100_s$s.npz"); done
for s in 57 58 59 60; do codes+=("c6_s$s=$C/u6_c11_scb_s${s}_u6.npz"); done
for s in 42 2 3 5; do codes+=("cpm_s$s=$C/c10_s${s}_u8.npz"); done
for s in 36 37 38 39 40; do codes+=("cpm_s$s=$C/s95_c10_acb_s${s}_u8.npz"); done
for s in 57 58 59 60 63; do codes+=("cpq_s$s=$C/u9_c11_scb_s${s}_u9.npz"); done
codes+=("cm4_s4=$C/c10to7_s4_u7.npz")
for c in "${codes[@]}"; do [ -f "${c#*=}" ] || { echo "missing ${c#*=}"; exit 1; }; done
nice -n 10 "$PY" "$S/nonlinear_complete.py" measure "$S/a.json" \
    --refs "$D/causal/${P}c10_20k.npz" "$D/causal/${Q}c11_20k_a100_s57.npz" --codes "${codes[@]}" | tee "$S/a.txt"

echo "$(date +%H:%M) 3. B: stage 95's bundles with the rbf decoder"
B=()
for s in 42 2 3 4 5; do B+=("p10_s$s=$D/causal/${P}c10_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done
for s in 36 37 38 39 40; do B+=("p10_s$s=$D/causal/${P}c10_20k_a100_s$s.npz"); done
for s in 42 2 3 4 5 36 37 38 39 40; do B+=("c8_s$s=$D/causal/stage95/bundles/c8_s$s.npz"); done
for s in 42 2 3 4 5; do B+=("m8_s$s=$D/causal/${P}c8_20k$([ "$s" = 42 ] || echo "_s$s").npz"); done
for s in 6 7 8 9 10 11 12 13 14 15; do B+=("m8_s$s=$D/causal/${P}c8_20k_a100_s$s.npz"); done
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --decoder rbf --bundles "${B[@]}" \
    --out "$S/tabular_rbfdecoder.json" > "$S/tabular_rbfdecoder.txt" 2>&1

echo "$(date +%H:%M) 4. summary"
"$PY" "$S/nonlinear_complete.py" summary "$S/a.json" "$D/causal/stage95/tabular.json" "$S/tabular_rbfdecoder.json" \
    | tee "$S/summary.txt"
echo "$(date +%H:%M) stage 96 done"
