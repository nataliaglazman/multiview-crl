#!/bin/bash
# Stage 145 C's scoring on the PC (rules in HANDOFF section 6, written before the runs), started by wait.sh once the
# five runs are copied back: each run's code and its untrained floor exported as bundles, rule C1 and the described
# measures (crop_rules.py), then step B's map on the crop codes for rule C2 (region_map.py), read beside step B's codes,
# as written and under revision 1 (every component above numerical zero kept; HANDOFF section 6, 7 Dec 13:15).
# One report at a time: it waits for other heavy reports to finish first.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage145
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
P=ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f 'chart_check\.py|causal_bundle\.py|pool_check\.py|tabular_benchmark|nonlinear_complete\.py|style_audit\.py|region_map\.py|crop_rules\.py|factor_map\.py|step_b_r1\.sh|read_map\.py|score_codes\.sh' > /dev/null; do
    sleep 300
done
trained=() floors=()
for s in 81 82 83 84 85; do
    n=${P}_s$s
    [ -f "$S/$n.npz" ] || nice -n 10 "$PY" "$S/crop_warm.py" export "$D/runs/$n" "$S/$n.npz" || exit 1
    [ -f "$S/floor_crop4_s$s.npz" ] || nice -n 10 "$PY" "$S/crop_warm.py" export "$D/runs/$n" \
        "$S/floor_crop4_s$s.npz" --untrained || exit 1
    trained+=("$S/$n.npz")
    floors+=("$S/floor_crop4_s$s.npz")
done
echo "$(date +%H:%M) rule C1 and the described measures"
nice -n 10 "$PY" "$S/crop_rules.py" score "$S/crop_rules.json" "${trained[@]}" "${floors[@]}" --jobs 6 || exit 1
"$PY" "$S/crop_rules.py" rules "$S/crop_rules.json" --summary "$S/crop_rules.txt"
echo "$(date +%H:%M) rule C2: step B's map on the crop codes"
nice -n 10 "$PY" "$S/region_map.py" score "$S/region_map_crops.json" "${trained[@]}" "${floors[@]}" --jobs 6 || exit 1
step_b=()
for f in region_map_codes.json region_map_c8.json region_map_c32.json; do
    [ -f "$S/$f" ] && step_b+=("$S/$f")
done
"$PY" "$S/region_map.py" rules "${step_b[@]}" "$S/region_map_crops.json" --summary "$S/region_map_with_crops.txt"
echo "$(date +%H:%M) rule C2 under revision 1: every code component above numerical zero kept"
nice -n 10 "$PY" "$S/region_map.py" score "$S/region_map_r1_crops.json" "${trained[@]}" "${floors[@]}" --jobs 6 \
    --revision 1 || exit 1
step_b_r1=()
for f in region_map_r1_codes.json region_map_r1_c8.json region_map_r1_c32.json; do
    [ -f "$S/$f" ] && step_b_r1+=("$S/$f")
done
"$PY" "$S/region_map.py" rules "${step_b_r1[@]}" "$S/region_map_r1_crops.json" --summary "$S/region_map_r1_with_crops.txt"
echo "$(date +%H:%M) stage 145 C scored: $S/crop_rules.txt, $S/region_map_with_crops.txt (as written) and" \
    "$S/region_map_r1_with_crops.txt (revision 1)"
echo "$(date +%H:%M) stage 149's rule C3: the read map on the crop codes"
T=$D/causal/stage149
nice -n 10 "$PY" "$T/read_map.py" score "$T/read_map_crops.json" "${trained[@]}" "${floors[@]}" --jobs 6 || exit 1
"$PY" "$T/read_map.py" rules "$T/ceiling.json" "$T/read_map_codes.json" "$T/read_map_c8.json" "$T/read_map_crops.json" \
    --summary "$T/read_map_with_crops.txt"
echo "$(date +%H:%M) stage 149 C3 scored: $T/read_map_with_crops.txt"
