#!/bin/bash
set -Eeu -o pipefail
trap 'echo "$(date -u) SCORE FAILED at line $LINENO"; exit 0' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
H=$D/stage475 A=$D/adni O=$D/adni/stage475
(cd "$H" && sha256sum --quiet -c train.sha256 && sha256sum --quiet -c score.sha256)
(cd "$D/stage462" && sha256sum --quiet -c score.sha256)
(cd "$D/stage447" && sha256sum --quiet -c frozen.sha256)
(cd "$D/stage418u" && sha256sum --quiet -c frozen_u.sha256)
check() { [[ $(sha256sum "$1" | cut -c1-12) == "$2" ]]; }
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
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage462:$D/stage447:$D/stage418own:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
for id in x{0,1,2,4}_s{42,1,2}; do sha256sum --quiet -c "$O/DONE_$id"; done
for s in 42 1 2; do sha256sum --quiet -c "$A/stage462/DONE_auto_s$s"; done
(cd "$A/stage462/score" && sha256sum --quiet -c receipt.sha256)
echo "$(date -u) SCORING"
python "$H/score475.py" "$A" > "$O/logs/scoring.log" 2>&1
if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/score/"{report.json,groups.npz}; then echo "SCORE FAILED identity check"; exit 0; fi
(cd "$O/score" && sha256sum report.json groups.npz > receipt.tmp && mv receipt.tmp receipt.sha256)
echo "$(date -u) SCORE DONE"
