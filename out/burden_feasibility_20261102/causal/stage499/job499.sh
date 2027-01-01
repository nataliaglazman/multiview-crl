#!/bin/bash
# Stage 499 (RULES.md): the parcels in the four other studies at the same agreement. Processors only, no training, no export. Runs inside a cluster job that is already up (start499.sh), at most 16 processes.   bash out/burden_feasibility_20261102/stage499/job499.sh
# Files with one row a person stay in adni/stage499 on the cluster. Always exits 0; the last line says how it ended. Pieces that are done are kept.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage499 O=$D/adni/stage499
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ -z "${S409_TRAIN:-}${S476_TRIAL:-}${S476_STEP:-}${S425_STUDIES:-}${S499_SMALL:-}" ] || [ -n "${S499_TRIAL:-}" ] || stop "a setting of the tests is on"
for f in stage499/frozen.sha256 stage492/frozen.sha256 stage487/frozen.sha256 stage486/frozen.sha256 stage481/frozen.sha256 stage476/frozen.sha256 stage418u/frozen_u.sha256; do (cd "$D/${f%/*}" && sha256sum -c --quiet "${f##*/}") || stop "a program of ${f%/*} changed"; done
for pair in stage431c/score431.py:729c3d87dc1c stage425/score425.py:1cdb1905d806 stage425/measures425.json:2333aba7e5b4 stage420/read420.py:fe8cf463afd5 stage409b/layers409.py:bcf613529532 stage406/read406.py:6a46f8b67c24 stage400/read400.py:3bec8d4ddf11 \
    stage384/read384.py:1a04d9eb9c43 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage304/quick/bias304.py:cc98d4b877ca stage90/panel_check.py:92e7c6423f08; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
(cd $A && sha256sum -c --quiet "$OLDPWD/$H/inputs499.sha256") || stop "an input changed"
mkdir -p $O/logs
JOBS=${S499_JOBS:-16}
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage492:$D/stage487:$D/stage486:$D/stage481:$D/stage476:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D/stage431c:$D/stage425:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 499 on $(hostname), $(nproc) processors; rules $(sha256sum $H/RULES.md | cut -c1-12)"
places() { # MODULE=FOLDER ...: every program comes from the folder it should
    python - $A/stage492b $A $O "$@" <<'END' || stop "a module comes from another place"
import importlib, sys
sys.argv, todo = ["", *sys.argv[1:4]], [x.split("=") for x in sys.argv[4:]]
for m, d in todo:
    assert importlib.import_module(m).__file__.split("/")[-2] == d, m
END
}
places score499=stage499 other492=stage492 score492=stage492 score463=stage492 netlist=stage492 score431=stage431c score425=stage425 read384=stage384
piece() { # NAME PROGRAM ARGS...
    [ -e "$O/logs/$1.done" ] && return 0
    python "${@:2}" > "$O/logs/$1.log" 2>&1 || { echo "$1 FAILED: $(tail -n 1 "$O/logs/$1.log" | cut -c1-500)"; return 1; }
    touch "$O/logs/$1.done"; echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-400)"
}
piece gate $H/score499.py gate $O --adni $A --jobs $JOBS || stop "on ADNI, before anything of the four studies was opened"
places recount499=stage499 recount492=stage492 recount492b=stage492 recount463=stage492   # recount463.py opens the four studies' list of people when it is loaded
piece strength $H/score499.py strength $O --adni $A --jobs $JOBS || stop "a piece failed"
piece pieces $H/score499.py pieces $O --adni $A --jobs $JOBS || stop "a piece failed"
piece answer $H/score499.py answer $O --adni $A || stop "a piece failed"
piece recount $H/recount499.py $A/stage492b $A $O $JOBS || stop "a piece failed"
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}|sub-[0-9A-Za-z]|ses-[0-9A-Za-z]|EPAD[0-9]{3}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
[ "$(tail -n 1 $O/logs/recount.log)" = "RECOUNT AGREES" ] || stop "the second program does not agree: nothing is read until this is explained"
echo "$(date '+%F %T') JOB DONE"
