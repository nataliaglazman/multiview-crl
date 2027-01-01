#!/bin/bash
# Stage 321 submission (rules: causal/stage321/NOTES.md). Only after the user's OK. Checks everything, copies this stage's two
# scripts and the second visits (synthetic scans, about 17 GB) to the Run:ai checkout's stage321/, submits five A100 jobs
# (one seed each, the five cells side by side), and starts wait321.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage321/submit321.sh      # checks only; prints what it would do
# S321_* redirect a rehearsal against a mock cluster on the PC (rehearse321.sh).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage321
LOCAL=${S321_LOCAL:-/data/natalia/synthetic_banks/stage321}
HOST=aicheadnode REPO=${S321_REPO:-/nfs/home/nglazman/crl-2/multiview-crl}
R=$REPO/$D
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
DRY=${DRY:-0}
FILES="pair321.py job_train.sh"
run() { if [ "$DRY" = 1 ]; then echo "+ $*" | cut -c1-520; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=60 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
grep -q "stage321/pair321.py:$(sha $S/pair321.py) " $S/job_train.sh || refuse "job_train.sh does not name this pair321.py"
want="CHECKED"; for f in visit321.py score321.py wait321.sh score321.sh $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
tail -n 1 "$LOCAL/scans.txt" | grep -qx 'GATE 1 passes' && [ -s "$LOCAL/READY321.json" ] || refuse "gate 1 has not passed in $LOCAL"
sums=$("$PY" -I -c "import json, sys; [print(v, '', k) for k, v in json.load(open(sys.argv[1]))['sha256'].items()]" "$LOCAL/READY321.json")
[ "$(wc -l <<< "$sums")" = 24 ] || refuse "READY321.json does not list 24 files"
echo "gate 1 passed on the PC"
# four files at a time: the bank is large, one after the other takes minutes
remote "cd $REPO && xargs -P 4 -d '\n' -n 1 sh -c 'echo \"\$0\" | sha256sum -c --quiet -'" < "$S/cluster_files.txt" \
    || refuse "a file the runs use is not the PC's"
echo "the cluster's trainer, code and main bank are the PC's ($(wc -l < "$S/cluster_files.txt") files)"
taken=$(remote "cd $R && ls -d stage321 runs/*_visits_* logs/*_visits_* logs/stage321_* 2> /dev/null" || true)
[ -z "$taken" ] || refuse "already on the cluster: $(tr '\n' ' ' <<< "$taken")"
here=$(ls -d "$D"/runs/*_nofield_fixedpos_visits_* 2> /dev/null || true)
[ -z "$here" ] || refuse "a run of this stage is already on the PC"
free=$(remote "df --output=avail -BG $REPO | tail -1 | tr -dc 0-9")
[ "${free:-0}" -ge 40 ] || refuse "only ${free:-no known} GB free beside the checkout on the cluster"
jobs=$(remote "runai training standard list --project nglazman --page-size 300 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$jobs" || refuse "runai's job list did not come back"
grep -q 'burden-s321-' <<< "$jobs" && refuse "a burden-s321 job exists"
echo "checks passed"
run remote "mkdir -p $R/stage321/visits $R/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage321/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage321/$f" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
done
if [ "$DRY" = 1 ]; then
    echo "+ copy $(awk '{print $2}' <<< "$sums" | wc -l) files ($(cd $LOCAL && du -shc r90 r60 r30 r00 | tail -1 | cut -f1)) from $LOCAL to $HOST:$R/stage321/visits/, compare all checksums, then copy READY321.json"
else
    echo "$(date '+%F %T') copying the second visits"
    tar cf - -C "$LOCAL" $(awk '{print $2}' <<< "$sums") | remote "tar xf - -C $R/stage321/visits" || refuse "the copy failed"
    remote "cd $R/stage321/visits && sha256sum -c --quiet -" <<< "$sums" || refuse "a second visit was not copied whole"
    scp -q -o BatchMode=yes "$LOCAL/READY321.json" "$HOST:$R/stage321/visits/READY321.json"
    echo "$(date '+%F %T') copied; every checksum equal"
fi
for s in 66 67 68 69 70; do
    # the job's own log is appended to, so every start the scheduler makes leaves its START line
    cmd="cd $REPO && bash $D/stage321/job_train.sh $s >> $D/logs/stage321_s$s.log 2>&1"
    run remote "runai training standard submit burden-s321-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
--run-as-user --large-shm --node-type A100 --gpu-devices-request 1 --cpu-core-request 16 --cpu-core-limit 32 \
--cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite \
--command -- bash -c \"$cmd\""
done
if [ "$DRY" = 1 ]; then echo "dry run: nothing was copied or submitted"; exit 0; fi
export S321_ROOT=$PWD
cd "$S"
setsid nohup bash -c "$(cat wait321.sh)" > wait.log 2>&1 < /dev/null &
echo $! > wait.pid
echo "submitted five jobs; wait321.sh (PID $(cat wait.pid)) is watching, log $S/wait.log"
