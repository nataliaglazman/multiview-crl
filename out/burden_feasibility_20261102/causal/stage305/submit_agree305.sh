#!/bin/bash
# Stage 305, seed agreement per parcel: only after the user's OK. Checks everything, copies agree305.py and job_agree.sh to
# the cluster's stage305/, and starts wait_agree305.sh, which submits one CPU job once the scoring job is done. It changes
# nothing of the running stage: not its scripts, watcher, scoring job or outputs.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage305/submit_agree305.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")"
HOST=aicheadnode R=/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102
DRY=${DRY:-0}
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage305/agree305.py:$(sha agree305.py) " job_agree.sh || refuse "job_agree.sh does not name this agree305.py"
want="CHECKED agree305.py $(sha agree305.py) job_agree.sh $(sha job_agree.sh) wait_agree305.sh $(sha wait_agree305.sh)"
grep -qxF "$want" checks_agree.txt || refuse "checks_agree.txt has no line for these files: $want"
echo "the tests were run on these files"
theirs=$(remote "cd $R && sha256sum stage305/score305.py stage222/seed_stability.py stage288/score288.py | awk '{print \$2, substr(\$1, 1, 12)}'")
for pair in stage305/score305.py:36e10d6ab10f stage222/seed_stability.py:daf32adad324 stage288/score288.py:ad4a01d71ae4; do
    grep -qx "${pair%%:*} ${pair##*:}" <<< "$theirs" || refuse "the cluster's ${pair%%:*} is not ${pair##*:}"
done
remote "cd $R && test ! -e stage305/agree305.py && test ! -e stage305/job_agree.sh && test ! -e adni/stage305/agree.json && test ! -e adni/logs/stage305_agree.log" \
    || refuse "a seed-agreement file is already on the cluster"
missing=$(remote "cd $R/adni && for s in 42 1 2; do for f in stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s\$s.npz \
    stage288/curves/c32_s\$s.json; do test -e \$f || echo \$f; done; done; \
    n=\$(ls stage288/exports_ckpt | grep -c _c32_20k_); test \$n = 30 || echo \"\$n of 30 exports of stage 288's 32-unit code\"")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
state=$(remote "tail -n 1 $R/adni/logs/stage305_score.log 2> /dev/null" || true)
grep -q "SCORING FAILED" <<< "$state" && refuse "the scoring job failed: $state"
echo "the reused code and earlier codes are there; scoring: ${state:-not started yet}"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'burden-s305-agree' <<< "$jobs" && refuse "a burden-s305-agree job exists"
echo "checks passed"
for f in agree305.py job_agree.sh; do
    run scp -q -o BatchMode=yes "$f" "$HOST:$R/stage305/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage305/$f" | cut -c1-12)" = "$(sha "$f")" ] || refuse "$f was not copied whole"
done
if [ "$DRY" = 1 ]; then
    echo "+ start wait_agree305.sh; after SCORING DONE it submits: $(grep -A3 'standard submit' wait_agree305.sh | tr -d '\\' | tr -s ' ' | tr '\n' ' ')"
else
    setsid nohup bash -c "$(cat wait_agree305.sh)" > wait_agree.log 2>&1 < /dev/null &
    echo $! > wait_agree.pid
    echo "wait_agree305.sh (PID $(cat wait_agree.pid)) submits the job once the scoring is done; log wait_agree.log"
fi
