#!/bin/bash
# Stage 447 (NOTES.md): own parts from saved codes. Processor job, no training, group numbers only. Always exits 0.   bash job447.sh now|late
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage447 W=${1:-}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
case "$W" in now | late) ;; *) stop "now or late?" ;; esac
O=$A/stage447/$W
(cd $H && sha256sum -c --quiet frozen.sha256) || stop "a frozen file changed"
(cd $D/stage418u && sha256sum -c --quiet frozen_u.sha256) || stop "stage 418u's programs changed"
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $D/stage418own/own418.py faefe0300d09
check $D/stage384/read384.py 1a04d9eb9c43
check $D/stage409b/layers409.py bcf613529532
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage371/all371.py 0f692bf4f4da
check $D/stage371/measures371.json fc3a1a5683bf
check $A/stage384/ids.npy 4536ed32a42e
check $A/stage418five/local/people.npz ed14c1d7d228
check $A/stage418five/local/own.npz a56133dc16d5
if [ $W = late ]; then
    grep -aq "READING DONE" $A/logs/stage427b_compare.log 2> /dev/null && [ -s $A/stage427/result.json ] || stop "stage 427 has no readings yet"
fi
mkdir -p $O/logs || stop "no folder"
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage418own:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date '+%F %T') START stage 447, $W, on $(hostname); rules $(sha256sum $H/NOTES.md | cut -c1-12)"
rm -f $O/result.txt $O/result.json $O/check.json $O/gate.json
for c in gate read check result; do
    python $H/own447.py $c $O --adni $A --which $W --jobs "${JOBS:-14}" > $O/logs/$c.log 2>&1 || stop "$c: $(tail -n 1 $O/logs/$c.log | cut -c1-400)"
    echo "$(date '+%F %T') $c: $(tail -n 1 $O/logs/$c.log | cut -c1-400)"
done
n=$(cat $O/*.txt $O/*.json $O/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
[ -s $O/result.txt ] && echo "$(date '+%F %T') JOB DONE own parts, $W" || stop "no result"
