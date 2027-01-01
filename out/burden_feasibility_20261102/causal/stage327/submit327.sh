#!/bin/bash
# Stage 327 submission (rules: causal/stage327/NOTES.md). The user's OK is for one CPU job on stage 319's saved models. Checks
# everything, copies this stage's scripts to the checkout's stage327/ and the new people's scans to adni/stage327/near/ (per-
# subject data: it stays on the cluster), submits the job (nodes h1 to h3 left out, as before) and starts wait327.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage327/submit327.sh      # checks only; prints what it would do
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102 S=out/burden_feasibility_20261102/causal/stage327
LOCAL=/data/natalia/longitudinal/bank2v_near_n4_96
HOST=aicheadnode REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
DRY=${DRY:-0}
FILES="codes327.py score327.py rates.csv job327.sh"
BANK="visit1_t1.npy visit1_flair.npy visit2_t1.npy visit2_flair.npy done.npy keep.npy alignment.npy people.csv bank.json"
run() { if [ "$DRY" = 1 ]; then echo "+ $*" | cut -c1-400; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
refuse() { echo "REFUSED: $*"; exit 1; }
for f in codes327.py score327.py rates.csv; do
    grep -q "stage327/$f:$(sha "$S/$f")[ ;]" "$S/job327.sh" || refuse "job327.sh does not name this $f"
done
want="CHECKED"; for f in $FILES; do want="$want $f $(sha "$S/$f")"; done
grep -qxF "$want" "$S/checks.txt" || refuse "checks.txt has no line for these files: $want"
echo "the tests were run on these files"
grep -q '^## Rules' "$S/NOTES.md" || refuse "NOTES.md has no rules yet"
if [ "$(tail -n 3 "$LOCAL/build.log" | grep -c '^CHECK passes')" != 1 ]; then
    [ "$DRY" = 1 ] || refuse "the new people's bank is not finished or its check did not pass"
    echo "NOTE (dry run): the new people's bank is not finished yet"
fi
taken=$(remote "cd $R && ls -d stage327 adni/stage327 2> /dev/null" || true)
[ -z "$taken" ] || refuse "already on the cluster: $(tr '\n' ' ' <<< "$taken")"
need="stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage319/score.json stage319/visits/people.csv stage319/visits/keep.npy"
for x in train val test; do need="$need bank_n4_96/${x}_t1.npy bank_n4_96/${x}_flair.npy bank_n4_96/${x}_ids.npy"; done
for a in S F; do for s in 42 1 2; do
    need="$need stage319/curves/${a}_s$s.json runs/adni_visits_${a}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s$s/report.json"
    for k in $(seq 250 250 6000); do need="$need runs/adni_visits_${a}_codebatch_predict0_c512_10k_j3_aeenc_scanonly_s$s/model_$(printf %05d "$k").pt"; done
done; done
missing=$(remote "cd $R/adni && for f in $need; do test -s \$f || echo \$f; done")
[ -z "$missing" ] || refuse "missing on the cluster: $(head -3 <<< "$missing" | tr '\n' ' ')"
echo "stage 319's 144 checkpoints, its bank and the tables are there; no stage 327 folder exists"
theirs=$(remote "cd $R && sha256sum $(grep -oE '(stage[0-9]+/|code_audit|residual)[a-z0-9_]*\.py:[0-9a-f]{12}' "$S/job327.sh" | grep -v stage327 | cut -d: -f1 | tr '\n' ' ') | awk '{print \$2, substr(\$1, 1, 12)}'")
while IFS=: read -r f h; do
    [ "$(awk -v f="$f" '$1 == f {print $2}' <<< "$theirs")" = "$h" ] || refuse "the cluster's $f is not $h"
done < <(grep -oE '(stage[0-9]+/|code_audit|residual)[a-z0-9_]*\.py:[0-9a-f]{12}' "$S/job327.sh" | grep -v stage327)
echo "the cluster's reused files are the expected ones ($(wc -l <<< "$theirs"))"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q 'Workload' <<< "$jobs" || refuse "runai's job list did not come back"
grep -q 'burden-s327' <<< "$jobs" && refuse "a burden-s327 job exists"
echo "checks passed"
run remote "mkdir -p $R/stage327 $R/adni/stage327/near $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage327/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/stage327/$f" | cut -c1-12)" = "$(sha "$S/$f")" ] || refuse "$f was not copied whole"
done
for f in $BANK; do
    run scp -q -o BatchMode=yes "$LOCAL/$f" "$HOST:$R/adni/stage327/near/$f"
    [ "$DRY" = 1 ] || [ "$(remote "sha256sum $R/adni/stage327/near/$f" | cut -c1-12)" = "$(sha "$LOCAL/$f")" ] || refuse "$f was not copied whole"
done
cmd="cd $REPO && bash $D/stage327/job327.sh >> $D/adni/logs/stage327.log 2>&1"
run remote "runai training standard submit burden-s327 --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
    --run-as-user --large-shm --exclude-node h1 --exclude-node h2 --exclude-node h3 --cpu-core-request 16 --cpu-core-limit 32 \
    --cpu-memory-request 64G --cpu-memory-limit 128G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite \
    --command -- bash -c \"$cmd\""
if [ "$DRY" != 1 ]; then
    cd "$S"
    setsid nohup bash -c "$(cat wait327.sh)" > wait.log 2>&1 < /dev/null &
    echo $! > wait.pid
    echo "submitted burden-s327; wait327.sh (PID $(cat wait.pid)) is watching, log $S/wait.log"
fi
