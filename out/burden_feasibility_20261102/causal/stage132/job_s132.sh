#!/bin/bash
# Stage 132 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 5 Dec about 10:38, before any result):
# stage 112b's confounding benchmark, unchanged (adni_confounding.py and adni_anchors.py as committed, copied beside
# this script), with the 64-, 256- and 512-unit codes' top 32 and 14 shared directions and their twins' added as
# adjustment sets. No training. Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage132/job_s132.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage132
F=$A/stage112/floors  # stage 112's twins, as stage 112b used them
export PYTHONPATH=$D/stage132:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 132 on $(hostname)"
python -c "import confounding_wide as CW
assert CW.__file__.endswith('/stage132/confounding_wide.py')
assert CW.A.__file__.endswith('/stage132/adni_anchors.py') and CW.C.__file__.endswith('/stage132/adni_confounding.py')
print('the pinned copies from stage132')"
codes=()
floors=()
charts=()
wide=()
for pick in c2:16:2 c:20:42 c3:32:1; do  # stage 112b's three picks
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$A/stage90/$folder/charts")
done
for w in 64 256 512; do
    folder=$(case $w in 64) echo stage109/c64 ;; 256) echo stage114/c256 ;; 512) echo stage127/c512 ;; esac)
    for s in 42 1 2; do
        name=adni_codebatch_predict1_c${w}_20k_s$s
        test -f "$A/$folder/exports/$name.npz" || { echo "missing $A/$folder/exports/$name.npz"; exit 1; }
        codes+=("c${w}s$s=$A/$folder/exports/$name.npz")
        wide+=("c${w}s$s")
        if [ "$w" != 512 ]; then floors+=("c${w}s$s=$A/stage118/floors/$name.npz"); fi
    done
done
python "$D/stage132/confounding_wide.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --tables "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --bank "$A/bank_n4_64" \
    --wide "${wide[@]}" --jobs 30 > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 132 DONE"
