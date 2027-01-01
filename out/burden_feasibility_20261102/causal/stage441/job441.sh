#!/bin/bash
# Stage 441, ONE CPU job (rules: RULES.md, RULES_ADD.md): saved codes only, nothing trained. Group results only; refuses to finish if an output holds a subject ID.
# fixed.txt: checksums of the programs, lists and paper-split codes; exports.txt: the eight new codes', taken before any score. Always exits 0 (a non-zero exit makes Run:ai start the pod again); finished steps are kept.
#   bash out/burden_feasibility_20261102/stage441/job441.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage441 H=$D/stage441
stop() { echo "$(date '+%F %T') JOB FAILED: $(sed -E 's/[0-9]{3}_S_[0-9]{3,5}/ID/g' <<< "$*")"; exit 0; }
[ "$(grep -c . "$H/exports.txt")" = 8 ] && [ "$(grep -c . "$H/fixed.txt")" = 20 ] || stop "the lists of checksums are not whole"
while read -r f sum; do
    [ "$(sha256sum "$D/$f" 2> /dev/null | cut -c1-64)" = "$sum" ] || stop "$f is not the checked file"
done < <(cat "$H/fixed.txt" "$H/exports.txt")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage386 JOBS=${S441_JOBS:-8}
mkdir -p "$O/logs" || stop "no folder"
echo "$(date '+%F %T') START stage 441 on $(hostname); rules $(sha256sum "$H/RULES.md" | cut -c1-64), additions $(sha256sum "$H/RULES_ADD.md" | cut -c1-12), new codes $(sha256sum "$H/exports.txt" | cut -c1-12)"
step() { # NAME FILE PROGRAM ARGS...
    local name=$1 file=$2; shift 2
    [ -s "$file" ] && { echo "$name was done before"; return 0; }
    python "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-300)"
    [ -s "$file" ] || stop "$name wrote nothing"
    echo "$(date '+%F %T') $name done"; grep -E '^(MEMORISED|READ|RECOUNT)' "$O/logs/$name.log"
}
step memorise "$O/memorise.json" "$H/mem441.py" memorise "$O/memorise.json" --adni "$A" --jobs "$JOBS"
step read "$O/read.json" "$H/mem441.py" read "$O/read.json" --adni "$A" --ref "$A/stage440/read.json" --jobs "$JOBS"
step recount "$O/recount.json" "$H/second441.py" "$O/recount.json" --adni "$A" --saved "$O/read.json" --names "$D/stage386/measures371.json" --jobs "$JOBS"
step rule "$O/rule.txt" "$H/mem441.py" rule "$O/rule.txt" --saved "$O/read.json" --mem "$O/memorise.json" --recount "$O/recount.json"
for f in "$O"/*.json "$O"/*.txt "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"
