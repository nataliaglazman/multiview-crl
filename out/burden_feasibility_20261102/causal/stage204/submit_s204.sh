#!/bin/bash
# Stage 204 submission (rules in causal/stage204/NOTES.md). Only after the user's OK. Checks, copies the scorer into the
# checkout's stage204/ (checksums checked), submits one CPU job (burden-s204), waits for it, copies back the aggregates
# (checked for subject IDs) and reads the rules into causal/stage204/rules.txt.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage204/submit_s204.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage204
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_agree_curve.py" > /dev/null 2>&1 || { echo "test_agree_curve.py fails"; exit 1; }
echo "the tests pass on the PC"
[ "$(sha256sum $S/batches.py | cut -c1-12)" = 101e156ede24 ] || { echo "batches.py is not stage 189's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
n=$(remote "ls $R/adni/stage193/exports/*_step*.npz 2> /dev/null | wc -l")
[ "$n" -ge 40 ] || { echo "stage 193's exports: $n of 40 on the cluster"; exit 1; }
remote "test -f $R/adni/stage193/score.json" || { echo "stage 193's score.json is missing on the cluster"; exit 1; }
remote "test ! -e $R/adni/stage204 && test ! -e $R/stage204" || { echo "adni/stage204 or stage204/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s204" <<< "$jobs"; then echo "a burden-s204 job already exists"; exit 1; fi
echo "checks passed: $n exports, stage 193's score.json, no stage 204 folder or job"
run remote "mkdir -p $R/stage204 $R/adni/stage204 $R/adni/logs"
for f in agree_curve.py batches.py seed_stability.py memorisation.py job_s204.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage204/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(sha256sum $S/$f | cut -c1-64)" = "$(remote "sha256sum $R/stage204/$f" | cut -c1-64)" ] \
            || { echo "$f did not copy intact"; exit 1; }
    fi
done
cmd="cd $REPO && bash $D/stage204/job_s204.sh > $D/adni/logs/stage204.log 2>&1"
run remote "runai training standard submit burden-s204 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && exit 0
echo "$(date '+%F %H:%M') submitted burden-s204"
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage204.log 2> /dev/null")
    echo "$(date '+%F %H:%M') $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:100}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    if remote "grep -qE 'Traceback|holds a subject ID|gate T' $R/adni/logs/stage204.log $R/adni/stage204/logs/score.log \
        2> /dev/null"; then echo "the job reports an error"; break; fi
done
mkdir -p "$S/logs"
for f in adni/stage204/score.json adni/logs/stage204.log adni/stage204/logs/score.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$S/logs/; [ "${f##*/}" = score.json ] && dest=$S/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f"; else echo "not copied ($n): $f"; fi
done
if [ -f "$S/score.json" ]; then
    PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. "$PY" "$S/agree_curve.py" rules "$S/score.json" \
        --score193 "$D/causal/stage193/score.json" --summary "$S/rules.txt"
fi
echo "$(date '+%F %H:%M') submit_s204.sh done"
