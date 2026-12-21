#!/bin/bash
# Stage 284's scoring on the PC (rules in causal/stage284/NOTES.md, written before the runs). The ten new runs must have
# finished (train284.sh). It waits while another scoring runs on the PC (stage 250's check). Each new run is bundled on
# the 1,000 test subjects with stage 277's bundle277.py, unchanged, with the pool export for the top-1 description
# (stage 277's ten exports are linked beside them). Then stage 96's measure, unchanged, in one call: the twenty E8 codes
# (stage 277's s6-s15 and this stage's s16-s25) with R8 (a20.json). Then summary284.py (gates G, G2, T and L; rule A2)
# and describe284.py (described).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage284
S277=$D/causal/stage277
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
BASE=$D:out/regional_pilot_20261028/shim:.
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0
R=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1
TOOLS='chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py|style_audit\.py'
scoring_now() { grep -qE "$TOOLS" <<< "$(ps -C python,python3 -o args=)"; }
waited=0
while scoring_now; do
    if [ "$waited" -ge 180 ]; then echo "$(date +%H:%M) still busy after 3 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs" "$S/pool"
e8=()
for s in 6 7 8 9 10 11 12 13 14 15; do
    n=${P}_c8_20k_s$s
    [ -f "$D/causal/$n.npz" ] || { echo "stage 277's bundle $D/causal/$n.npz is missing"; exit 1; }
    [ -f "$S277/pool/$n.npz" ] || { echo "stage 277's pool export $S277/pool/$n.npz is missing"; exit 1; }
    ln -sfn "../../stage277/pool/$n.npz" "$S/pool/$n.npz"
    e8+=("e8_s$s=$D/causal/$n.npz")
done
for s in 16 17 18 19 20 21 22 23 24 25; do
    n=${P}_c8_20k_s$s
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle e8_s$s"
        PYTHONPATH=$D/causal/stage267:$BASE "$PY" "$S277/bundle277.py" "$D/runs/$n" "$D/causal/$n.npz" \
            --pool "$S/pool/$n.npz" > "$S/logs/bundle_e8_s$s.log" 2>&1
    fi
    e8+=("e8_s$s=$D/causal/$n.npz")
done
r8=()
for s in 6 7 8 9 10 11 12 13 14 15; do r8+=("r8_s$s=$D/causal/${R}_c8_20k_a100_s$s.npz"); done
for pair in "${r8[@]}"; do [ -f "${pair#*=}" ] || { echo "reference bundle ${pair#*=} is missing"; exit 1; }; done
M=$D/causal/stage96/nonlinear_complete.py
REF=$D/causal/${R}_c8_20k_a100_s6.npz
echo "$(date +%H:%M) stage 96's measure, the twenty E8 codes with R8"
PYTHONPATH=$BASE "$PY" "$M" measure "$S/a20.json" --refs "$REF" --codes "${e8[@]}" "${r8[@]}" > "$S/a20.txt" 2>&1
echo "$(date +%H:%M) summary (gates, rule A2)"
PYTHONPATH=$BASE "$PY" "$S/summary284.py" "$S" --json "$S/summary.json" > "$S/summary.txt" 2>&1
echo "$(date +%H:%M) described checks"
PYTHONPATH=$BASE "$PY" "$S/describe284.py" > "$S/describe.txt" 2>&1
echo "$(date +%H:%M) stage 284 scored"
