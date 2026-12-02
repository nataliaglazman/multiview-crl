#!/bin/bash
# Stage 100, an early read (the user asked for the result sooner, 1 Dec about 14:20): the AnInfoNCE runs already
# finished, scored as score.sh will score all ten. Bundles, then one pool_check.py detect with those seeds' AnInfoNCE
# codes (an8_sN) and the same seeds' cosine-InfoNCE reference (c8_sN). Writes causal/stage100/early/. Rule G is read on
# all ten by score.sh; this preview decides nothing unless the finished seeds already settle it.
#   bash causal/stage100/score_early.sh SEED...
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage100
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
A=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100
C=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_a100
tag=$(echo "$@" | tr ' ' '_')
mkdir -p "$S/early" "$S/logs"
PAIRS=()
for s in "$@"; do
    n=${A}_s$s
    grep -qx DONE "$D/logs/$n.log" || { echo "$n is not finished or not copied back"; exit 1; }
    if [ ! "$D/causal/$n.npz" -nt "$D/runs/$n/model.pt" ]; then
        echo "$(date +%H:%M) bundle s$s"
        nice -n 10 "$PY" "$D/causal_bundle.py" "$D/runs/$n" "$D/causal/$n.npz" > "$S/logs/bundle_s$s.log" 2>&1
    fi
    PAIRS+=("an8_s$s=$n" "c8_s$s=${C}_s$s")
done
echo "$(date +%H:%M) pool_check detect, seeds $*"
nice -n 10 "$PY" "$D/pool_check.py" detect "$S/early/detect_s$tag.json" "${PAIRS[@]}" --subsets 3 \
    > "$S/early/detect_s$tag.txt" 2>&1
"$PY" - "$S/early/detect_s$tag.json" << 'EOF'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
seeds = sorted({int(k.rsplit("_s", 1)[1]) for k in rows})
held = {"an8": 0, "c8": 0}
print("seed  AnInfoNCE (an8)                              cosine reference (c8)")
for s in seeds:
    cells = []
    for arm in ("an8", "c8"):
        r = rows[f"{arm}_s{s}"]
        held[arm] += bool(r["holds"])
        cells.append(f"{'holds' if r['holds'] else 'fails'} last {r['last'][0]:+.2f}/{r['last'][1]:+.2f} worst {r['worst'][0]:.2f}/{r['worst'][1]:.2f}")
    print(f"s{s:<4d}" + "  |  ".join(cells))
n = len(seeds)
print(f"\nAnInfoNCE holds {held['an8']} of {n}; the reference {held['c8']} of {n}")
fails = n - held["an8"]
print(f"rule G needs 8 of 10 to work and at most 5 to fail: with {10 - n} seeds to come, AnInfoNCE can end at "
      f"{held['an8']}-{held['an8'] + 10 - n} of 10")
EOF
echo "$(date +%H:%M) early read done"
