#!/bin/bash
# Stage 319 submission (rules: causal/stage319/NOTES.md). Only after the user's OK. Checks everything, copies this stage's
# scripts to the checkout's stage319/ and the two-visit bank to adni/stage319/visits/ (per-subject data: it stays on the
# cluster), submits three V100 jobs (one seed each, both arms side by side; A100 nodes and h1-h3 excluded, as in stages
# 267 and 288), and starts wait319.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage319/submit319.sh      # checks only; prints what it would do
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage319
LOCAL=/data/natalia/longitudinal/bank2v_n4_96
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
DRY=${DRY:-0}
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
FILES="pair319.py curve319.py score319.py job_train.sh job_score.sh"
BANK="visit1_t1.npy visit1_flair.npy visit2_t1.npy visit2_flair.npy done.npy keep.npy alignment.npy people.csv bank.json"
run() { if [ "$DRY" = 1 ]; then echo "+ $*" | cut -c1-400; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in pair319.py:job_train.sh curve319.py:job_train.sh score319.py:job_score.sh; do
    grep -q "stage319/${f%%:*}:$(sha "$S/${f%%:*}")[ ;]" "$S/${f##*:}" || refuse "${f##*:} does not name this ${f%%:*}"
done
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
if [ "$(tail -n 3 "$LOCAL/build.log" | grep -c '^CHECK passes')" != 1 ]; then
    [ "$DRY" = 1 ] || refuse "the two-visit bank is not finished or its check did not pass"
    echo "NOTE (dry run): the two-visit bank is not finished yet"
fi
theirs=$(remote "cd $R && sha256sum stage301/warm.py stage301/run_resumable.sh stage301/resume301.py stage228/warm.py \
    stage228/export228.py code_audit.py stage90/adni_width.py stage251/score251.py stage187/own_parts.py stage187/retrain.py \
    stage187/adni_anchors.py stage187/shared_measures.py stage187/width.py stage187/code_to_code.py \
    | awk '{print \$2, substr(\$1, 1, 12)}'")
while read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < "$S/cluster_files.txt"
echo "the cluster's reused files are the expected ones ($(wc -l < "$S/cluster_files.txt"))"
taken=$(remote "cd $R && ls -d stage319 adni/stage319 adni/runs/adni_visits_* adni/logs/adni_visits_* adni/logs/stage319_* 2> /dev/null" || true)
[ -z "$taken" ] || refuse "already on the cluster: $(tr '\n' ' ' <<< "$taken")"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv bank_n4_96/basis_t1.npz bank_n4_96/basis_flair.npz"
for x in train val test; do need="$need bank_n4_96/${x}_t1.npy bank_n4_96/${x}_flair.npy bank_n4_96/${x}_ids.npy"; done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $missing"
echo "the bank and tables are there; no stage 319 folder or run exists"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$jobs" || refuse "runai's job list did not come back"
grep -q 'burden-s319-' <<< "$jobs" && refuse "a burden-s319 job exists"
echo "checks passed"
run remote "mkdir -p $R/stage319 $R/adni/stage319/visits $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage319/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage319/$f" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
done
for f in $BANK; do
    run scp -q -o BatchMode=yes "$LOCAL/$f" "$HOST:$R/adni/stage319/visits/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/adni/stage319/visits/$f" | cut -c1-12)" = "$(sha "$LOCAL/$f")" ] || refuse "$f was not copied whole"
done
for s in 42 1 2; do
    cmd="cd $REPO && bash $D/stage319/job_train.sh $s >> $D/adni/logs/stage319_s$s.log 2>&1"
    run remote "runai training standard submit burden-s319-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
        --run-as-user --large-shm $EXCLUDE --gpu-devices-request 1 --cpu-core-request 6 --cpu-core-limit 16 \
        --cpu-memory-request 48G --cpu-memory-limit 96G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite \
        --command -- bash -c \"$cmd\""
done
if [ "$DRY" != 1 ]; then
    cd "$S"
    setsid nohup bash -c "$(cat wait319.sh)" > wait.log 2>&1 < /dev/null &
    echo $! > wait.pid
    echo "submitted three jobs; wait319.sh (PID $(cat wait.pid)) is watching, log $S/wait.log"
fi
