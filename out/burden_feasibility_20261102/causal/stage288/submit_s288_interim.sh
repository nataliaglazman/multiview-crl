#!/bin/bash
# Stage 288's interim scoring submission (causal/stage288/NOTES.md, "Interim read"; the user: "Score the rest now", 21
# Dec). Checks first, copies job_s288_interim.sh into the checkout's stage288/ (checksum checked), submits one CPU job
# (burden-s288-interim; no "score" in the name, which wait_s288.sh's retry looks for) and starts wait_s288_interim.sh
# from memory. The final scoring job (burden-s288-score, submitted by wait_s288.sh) is untouched.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage288/submit_s288_interim.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage288
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
(cd $S && PYTHONPATH=.:../stage260:../stage222:../stage251:../stage272 OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q test_interim288 > /dev/null 2>&1) || { echo "test_interim288 fails"; exit 1; }
echo "the interim test passes on the PC"
[ "$(sha256sum $S/score288.py | cut -c1-12)" = ad4a01d71ae4 ] || { echo "the PC's score288.py is not ad4a01d71ae4"; exit 1; }
[ "$(remote "sha256sum $R/stage288/score288.py" | cut -c1-12)" = ad4a01d71ae4 ] \
    || { echo "the cluster's stage288/score288.py is not ad4a01d71ae4"; exit 1; }
grep -q "^SCORE_SHA=ad4a01d71ae4$" $S/job_s288_interim.sh || { echo "job_s288_interim.sh does not name ad4a01d71ae4"; exit 1; }
want="DONE_ae"
for w in 256 128 64 32 16 8; do
    for s in 42 1 2; do
        case "$w-$s" in 256-1|128-2) continue ;; esac
        want="$want DONE_c${w}_s$s"
    done
done
missing=$(remote "cd $R/adni/stage288 && for f in $want; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "not finished yet: $missing"; exit 1; }
echo "the seventeen jobs other than the two moved runs are done"
remote "test ! -e $R/adni/stage288/interim" || { echo "adni/stage288/interim already exists"; exit 1; }
[ ! -e "$S/interim" ] || { echo "causal/stage288/interim already exists on the PC"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s288-interim" <<< "$jobs"; then echo "burden-s288-interim already exists"; exit 1; fi
echo "checks passed"
run scp -q -o BatchMode=yes "$S/job_s288_interim.sh" "$HOST:$R/stage288/job_s288_interim.sh"
if [ "${DRY:-0}" != 1 ]; then
    [ "$(remote "sha256sum $R/stage288/job_s288_interim.sh" | cut -c1-64)" = "$(sha256sum $S/job_s288_interim.sh | cut -c1-64)" ] \
        || { echo "the cluster's job_s288_interim.sh is not the PC's"; exit 1; }
    echo "job_s288_interim.sh copied"
fi
cmd="cd $REPO && bash $D/stage288/job_s288_interim.sh > $D/adni/logs/stage288_interim.log 2>&1"
run remote "runai training standard submit burden-s288-interim --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    cd "$S"
    setsid nohup bash -c "$(cat wait_s288_interim.sh)" > wait_interim.log 2>&1 < /dev/null &
    echo $! > wait_interim.pid
    cd - > /dev/null
    echo "submitted burden-s288-interim; wait_s288_interim.sh (PID $(cat "$S/wait_interim.pid")) is watching (log $S/wait_interim.log)"
fi
