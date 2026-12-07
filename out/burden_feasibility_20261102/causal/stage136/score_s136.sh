#!/bin/bash
# Stage 136's scoring on the PC (rules in HANDOFF section 6, written 5 Dec about 17:08, before any result). The five
# 16-unit reconstruction runs must be back (wait_s136.sh). It waits while another scoring runs on the PC, then, with the
# existing tools unchanged and the references in the same calls (ae16_sN against stage 99's c16_sN at seeds 76-80), as
# stage 123's score.sh:
#   bundles for the new runs; pool_check.py detect (the linear hold rule); stage 96's kernel readout (completeness);
#   style_audit.py; the causal benchmark (rbf learner effects with stage 123's settings; rbf decoder discovery);
# then width_gap.py measure (stage 135's per-factor readout, decomposition and spectra) and width_gap.py rules.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage136
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
AE=ssl_ae_recon_restail_t104_causal_nofield_fixedpos
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1
waited=0
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|panel_check\.py|tabular_benchmark|section_complete\.py|backbone_chart\.py|nonlinear_complete\.py|style_audit\.py|lesion_share\.py|width_gap\.py' > /dev/null; do
    if [ "$waited" -ge 240 ]; then echo "$(date +%H:%M) still busy after 4 hours; stopping"; exit 1; fi
    if [ "$waited" = 0 ]; then echo "$(date +%H:%M) another scoring is running on the PC; waiting"; fi
    sleep 300
    waited=$((waited + 5))
done
mkdir -p "$S/logs"
PAIRS=()
CODES=()
BUNDLES=()
RUNS=()
for s in 76 77 78 79 80; do
    n=${AE}_c16_20k_a100_s$s
    m=${C}_c16_20k_a100_s$s
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    [ -f "$D/causal/$m.npz" ] || { echo "the reference bundle $m is missing"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle ae16 s$s"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_ae16_s$s.log" 2>&1
    fi
    PAIRS+=("ae16_s$s=$n" "c16_s$s=$m")
    CODES+=("ae16_s$s=$D/causal/$n.npz" "c16_s$s=$D/causal/$m.npz")
    BUNDLES+=("ae16_s$s=$D/causal/$n.npz" "c16_s$s=$D/causal/$m.npz")
    RUNS+=("$D/runs/$n" "$D/runs/$m")
done
echo "$(date +%H:%M) pool_check detect"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/detect.json" "${PAIRS[@]}" --subsets 3 > "$S/detect.txt" 2>&1
echo "$(date +%H:%M) stage 96's kernel readout"
nice -n 10 "$PY" "$D/causal/stage96/nonlinear_complete.py" measure "$S/a.json" --refs "$D/causal/${C}_c8_20k_a100_s6.npz" \
    --codes "${CODES[@]}" > "$S/a.txt" 2>&1
echo "$(date +%H:%M) style audit"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$D/style_audit.py" "$S/style.json" \
    "${RUNS[@]}" > "$S/style.txt" 2>&1
echo "$(date +%H:%M) causal benchmark"
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --learner rbf --effects-only --bundles "${BUNDLES[@]}" \
    --out "$S/tabular_rbf.json" > "$S/tabular_rbf.txt" 2>&1
nice -n 10 "$PY" -m eval.causal.tabular_benchmark --view each --decoder rbf --bundles "${BUNDLES[@]}" \
    --out "$S/tabular_rbfdecoder.json" > "$S/tabular_rbfdecoder.txt" 2>&1
echo "$(date +%H:%M) per-factor readout, decomposition, spectra"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 "$PY" "$S/width_gap.py" measure "$S" --jobs 8 \
    > "$S/measure.txt" 2>&1
"$PY" "$S/width_gap.py" rules "$S" --summary "$S/rules.txt"
echo "$(date +%H:%M) stage 136 scored"
