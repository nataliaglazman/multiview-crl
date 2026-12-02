#!/bin/bash
# Stage 105 on the PC: the user's OK on 2 Dec about 08:55 to copy its per-subject inputs here, after Run:ai refused
# one cluster submission and left two others stuck in Deleting before they started. The rules are unchanged (HANDOFF
# section 6, written 1 Dec before any result). The script:
#   - copies from the cluster's adni/ into $W, outside the repo so nothing per subject can be committed: the bank,
#     stage 90's nine runs, nine code exports and three chart folders. Every file's sha256 is checked against the
#     cluster's;
#   - rebuilds the anchor table from the PC's sources into $W and checks it against the cluster's copy (9b483b2b54c1);
#   - runs job_s105.sh's three steps from $W, where the runs' relative bank path resolves: the untrained twins (GPU),
#     the scoring (16 threads), the reading.
# The aggregate reports (score.json, s105.txt) go to causal/stage105/. The copies, the twins, the table and the score
# log stay in $W, to be deleted after the read.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
W=${W:-/data/natalia/stage105_pc}
A=$D/adni
O=$A/stage105
HERE=$REPO/$D/causal/stage105
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
FREESURFER=${FREESURFER:-/home/ng24/projects/siemens/data_adni/freesurfer.csv}
TABLE_SHA=9b483b2b54c1
export PYTHONPATH=$REPO/$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export PYTHONUNBUFFERED=1
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
echo "$(date '+%F %T') stage 105 on $(hostname), working in $W"
test ! -e "$HERE/score.json" || { echo "stage 105 has already scored ($HERE/score.json)"; exit 1; }

entries=()
paths=()
for pass in c2:16 c:20 c3:32; do
    folder=${pass%%:*}
    units=${pass##*:}
    for seed in 42 1 2; do
        name=adni_codebatch_predict1_c${units}_20k_s$seed
        entries+=("$folder:$name")
        paths+=("runs/$name" "stage90/$folder/exports/$name.npz")
    done
    paths+=("stage90/$folder/charts")
done
paths+=("bank_n4_64")

mkdir -p "$W/$A" "$W/$O/floors" "$W/$O/logs"
printf '%s\n' "${paths[@]}" > "$W/$O/inputs.txt"
rsync -a -r --files-from="$W/$O/inputs.txt" "$HOST:$R/adni/" "$W/$A/"
echo "$(date '+%F %T') copied $(du -sh "$W/$A" | cut -f1)"
ssh -o BatchMode=yes "$HOST" "cd $R/adni && find ${paths[*]} -type f | sort | xargs sha256sum" > "$W/$O/sha_cluster.txt"
(cd "$W/$A" && find "${paths[@]}" -type f | sort | xargs sha256sum) > "$W/$O/sha_pc.txt"
if ! cmp -s "$W/$O/sha_cluster.txt" "$W/$O/sha_pc.txt"; then
    echo "the copies differ from the cluster's:"
    diff "$W/$O/sha_cluster.txt" "$W/$O/sha_pc.txt" | head
    exit 1
fi
echo "$(date '+%F %T') all $(wc -l < "$W/$O/sha_pc.txt") files match the cluster's sha256"

"$PY" "$REPO/$D/adni_anchors.py" table "$W/$O/anchors.csv" --freesurfer "$FREESURFER" \
    --registered /data/natalia/ADNI_registered --raw /data/natalia/ADNI /data/natalia/ADNI_FLAIR/ADNI
sha=$(sha256sum "$W/$O/anchors.csv" | cut -c1-12)
[ "$sha" = "$TABLE_SHA" ] || { echo "the table is not the cluster's ($sha against $TABLE_SHA)"; exit 1; }
echo "$(date '+%F %T') the anchor table matches the cluster's ($sha)"

cd "$W"
runs=()
codes=()
floors=()
for entry in "${entries[@]}"; do
    folder=${entry%%:*}
    name=${entry##*:}
    runs+=("$A/runs/$name")
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$O/floors/$name.npz")
done
charts=("$A/stage90/c2/charts" "$A/stage90/c/charts" "$A/stage90/c3/charts")

threads 8
"$PY" "$REPO/$D/adni_anchors.py" floor "$O/floors" "${runs[@]}"
echo "$(date '+%F %T') twins exported"

threads 16
"$PY" "$REPO/$D/adni_anchors.py" score "$HERE/score.json" --anchors "$O/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" \
    --bank "$A/bank_n4_64" > "$W/$O/logs/score.log" 2>&1
echo "$(date '+%F %T') scored"
"$PY" "$REPO/$D/adni_anchors.py" read "$HERE/score.json" > "$HERE/s105.txt" 2>&1
cat "$HERE/s105.txt"
echo "$(date '+%F %T') stage 105 DONE"
