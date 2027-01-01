#!/bin/bash
# Stage 295, the fourth amendment (NOTES.md, 22 Dec; the user: "Switch them"): puts stage 301's three files and job
# script 2 (runai/job_resume.sh) on the Run:ai checkout and makes job script 2 the stage's stage295/job.sh there.
#   bash out/burden_feasibility_20261102/causal/stage295/switch295.sh        (DRY=1: checks only, nothing written)
# Nothing is deleted or submitted and no running job is touched:
#   - stage301/ is a new, untracked folder on the cluster (like stage295/); an existing file there must be identical;
#   - the first job script keeps its file: it gets a second name, job_v1.sh (a hard link), before job.sh is renamed
#     over, so a shell that has it open in a running job reads on from the same file;
#   - job.sh changes by a rename of a complete, checksum-checked file, never by an edit in place.
# A job reads job.sh only when Run:ai starts it, so only a job that is moved (or starts for the first time) runs
# job script 2. To go back: mv stage295/job_v1.sh stage295/job.sh on the cluster.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
FIRST=44fae4ed57625cbc   # runai/job.sh, the first job script (sha256, 16 characters)
COPY_SHA=74919e5963e4
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 $HOST "$@"; }
sum() { sha256sum "$1" | cut -c1-64; }
rsum() { remote "sha256sum $1 2> /dev/null || true" | cut -c1-64; }
stop() { echo "STOPPED: $1"; exit 1; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "DRY: $*"; else "$@"; fi; }

[ "$(sum $D/causal/stage301/warm.py | cut -c1-12)" = $COPY_SHA ] || stop "stage 301's warm.py on the PC is not $COPY_SHA"
grep -q "^COPY_SHA=$COPY_SHA$" $S/runai/job_resume.sh || stop "job_resume.sh names another copy"
[ "$(sum $S/runai/job.sh | cut -c1-16)" = $FIRST ] || stop "runai/job.sh on the PC is not the first job script"
bash -n $S/runai/job_resume.sh || stop "job_resume.sh does not parse"
new=$(sum $S/runai/job_resume.sh)
there=$(rsum $R/stage295/job.sh)
[ "$there" != "$new" ] || { echo "stage295/job.sh on the cluster is already job script 2 (${new:0:12}); nothing to do"; exit 0; }
[ "${there:0:16}" = $FIRST ] || stop "stage295/job.sh on the cluster is neither job script (${there:0:12})"
[ -z "$(rsum $R/stage295/job_v1.sh)" ] || stop "stage295/job_v1.sh already exists on the cluster"

echo "$(date '+%F %T') stage 301's files -> $HOST:$R/stage301/"
run remote "mkdir -p $R/stage301 $R/stage295/aside"
for f in warm.py run_resumable.sh resume301.py; do
    here=$(sum $D/causal/stage301/$f)
    there=$(rsum $R/stage301/$f)
    if [ "$there" = "$here" ]; then echo "   $f already there (${here:0:12})"; continue; fi
    [ -z "$there" ] || stop "$R/stage301/$f exists and differs"
    run scp -q -o BatchMode=yes $D/causal/stage301/$f $HOST:$R/stage301/$f.part
    run remote "mv $R/stage301/$f.part $R/stage301/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(rsum $R/stage301/$f)" = "$here" ] || stop "checksum differs for stage301/$f"
        echo "   copied $f (${here:0:12})"
    fi
done

echo "$(date '+%F %T') job script 2 -> $HOST:$R/stage295/job.sh"
run scp -q -o BatchMode=yes $S/runai/job_resume.sh $HOST:$R/stage295/job.sh.new
if [ "${DRY:-0}" != 1 ]; then
    [ "$(rsum $R/stage295/job.sh.new)" = "$new" ] || stop "checksum differs for stage295/job.sh.new"
    remote "bash -n $R/stage295/job.sh.new" || stop "job script 2 does not parse on the cluster"
fi
run remote "ln $R/stage295/job.sh $R/stage295/job_v1.sh && mv $R/stage295/job.sh.new $R/stage295/job.sh"
if [ "${DRY:-0}" != 1 ]; then
    [ "$(rsum $R/stage295/job.sh)" = "$new" ] || stop "stage295/job.sh is not job script 2 after the rename"
    [ "$(rsum $R/stage295/job_v1.sh | cut -c1-16)" = $FIRST ] || stop "stage295/job_v1.sh is not the first job script"
    echo "$(date '+%F %T') SWITCHED: stage295/job.sh is job script 2 (${new:0:12}); the first is stage295/job_v1.sh"
    remote "ls -la $R/stage295 $R/stage301 | cut -c1-110"
fi
