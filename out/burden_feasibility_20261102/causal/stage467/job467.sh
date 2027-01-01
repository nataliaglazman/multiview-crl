#!/bin/bash
# Stage 467, one job without a GPU (rules: RULES.md). Nothing is trained. Reader, files and checks as stage 462's job_score.sh. Always exits 0, so that Run:ai does not start it again; the last line says how it ended.
set -Eeu -o pipefail
trap 'echo "$(date -u) JOB FAILED at line $LINENO: $(tail -n 1 "${O:-/nowhere}/logs/score.log" 2> /dev/null | cut -c1-300)"; exit 0' ERR
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
H=$D/stage467 A=$D/adni O=$D/adni/stage467
mkdir -p "$O/logs"
(cd "$H" && sha256sum --quiet -c files.sha256)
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
(cd "$A/stage462/score" && sha256sum --quiet -c receipt.sha256)
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage447:$D/stage418own:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
echo "$(date -u) START stage 467; rules $(sha256sum "$H/RULES.md" | cut -c1-12)"
python "$H/score467.py" "$A" "$O/score" --jobs 14 > "$O/logs/score.log" 2>&1
python "$H/recount467.py" "$O/score" > "$O/score/recount.txt" 2>> "$O/logs/score.log"
if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$O/score/"{result.json,result.txt,groups.npz,recount.txt}; then echo "JOB FAILED: the outputs hold a participant's ID"; exit 0; fi
(cd "$O/score" && sha256sum result.json result.txt groups.npz recount.txt > receipt.tmp && mv receipt.tmp receipt.sha256)
echo "$(date -u) JOB DONE"
