#!/bin/bash
# Stage 346: submits the one CPU job that reads stage 338's saved codes with few labelled people. No GPU, no training.
# Checks first: every pinned file on the cluster, no earlier result or job.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage346/submit_s346.sh      # checks only
set -euo pipefail
[ $# = 0 ] || { echo "takes no words; for checks only put DRY=1 in front"; exit 1; }
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage346
JOB=burden-s346
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
for f in few.py score346.py; do
    grep -q "stage346/$f $(sha256sum $S/$f | cut -c1-12)$" $S/job_s346.sh || { echo "job_s346.sh does not name this $f"; exit 1; }
done
state=$(remote "cd $R/adni && test -e stage346/score.json && echo has-result
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage281/score.json stage336/score.json stage338/test/score.json; do test -e \$f || echo missing \$f; done
runai training standard list --project nglazman 2>&1 | grep -i -E 'authentication failed|token has expired|runai login|^ *$JOB ' | head -3; echo end")
grep -q '^end$' <<< "$state" || { echo "the remote check did not finish"; exit 1; }
if grep -E '^(has-result|missing)' <<< "$state"; then echo "REFUSED: see above"; exit 1; fi
if grep -q "$JOB" <<< "$state"; then echo "a $JOB job already exists"; exit 1; fi
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$state"; then echo "Run:ai's login has expired"; exit 6; fi
pins=$(grep '^check \$' $S/job_s346.sh | grep -v 'stage346/' | sed 's,^check \$D/,,; s,^check \$A/,adni/,')
wrong=$(remote "cd $R && while read -r p h; do [ \"\$(sha256sum \$p | cut -c1-12)\" = \$h ] || echo \$p; done" <<< "$pins")
[ -z "$wrong" ] || { echo "not the pinned file on the cluster: $wrong"; exit 1; }
echo "$(wc -l <<< "$pins") files on the cluster are the checked ones; checks passed"
run remote "mkdir -p $R/stage346 $R/adni/stage346/logs $R/adni/logs"
for f in job_s346.sh few.py score346.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage346/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage346/$f" | cut -c1-64)" ] || { echo "$f did not copy"; exit 1; }
done
cmd="cd $REPO && bash $D/stage346/job_s346.sh >> $D/adni/logs/stage346.log 2>&1; exit 0"  # exit 0: a real failure is not tried again; a move is
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 20 \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 32G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$(date '+%F %T') $JOB: ${DRY:+dry run, nothing }submitted"
