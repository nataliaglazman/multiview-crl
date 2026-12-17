#!/bin/bash
# Stage 236 submission (rules in causal/stage236/NOTES.md). Only after the user's OK. Checks (the tests, the copied
# modules' checksums, the exports on the cluster, no stage 236 folder or job, Run:ai logged in), copies the scorer into
# the checkout's stage236/ (checksums checked), submits one CPU job, waits for it, copies back the aggregates (checked
# for subject IDs) and reads the rules into causal/stage236/rules[_TAG].txt.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage236/submit_s236.sh            # checks only
#   TAG=s228 bash out/burden_feasibility_20261102/causal/stage236/submit_s236.sh         # the second job, once stage
#                                                                                        # 228's arms are exported
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage236
TAG=${TAG:-}
SUF=${TAG:+_$TAG}
JOB=burden-s236${TAG:+-$TAG}
LOG=adni/logs/stage236$SUF.log
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:.
FILES="rescore236.py recon_check.py batches.py seed_stability.py memorisation.py job_s236.sh"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'" || true
}

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_rescore236.py" > /dev/null 2>&1 || { echo "test_rescore236.py fails"; exit 1; }
echo "the tests pass on the PC"
for pair in batches.py:101e156ede24 seed_stability.py:daf32adad324 memorisation.py:ae0cecd5ed06 \
    recon_check.py:f96c11f2fbc5; do
    f=${pair%%:*}
    [ "$(sha256sum "$S/$f" | cut -c1-12)" = "${pair##*:}" ] || { echo "$f is not the unchanged copy"; exit 1; }
done
echo "the copied modules are unchanged (stage 189's batches, 184's seed_stability, 188's memorisation, 219's recon_check)"
need=$("$PY" -c "import rescore236 as R; print(' '.join(R.expected()))")
optional=$("$PY" -c "import rescore236 as R; print(' '.join(R.expected(True)))")
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "all $(wc -w <<< "$need") required exports are on the cluster"
present=$(remote "cd $R/adni && for f in $optional; do test -e \$f && echo \$f; done; true")
echo "stage 228's exports on the cluster: $(wc -w <<< "$present") of $(wc -w <<< "$optional") (scored when present)"
if [ -n "$TAG" ]; then
    [ -n "$present" ] || { echo "TAG=$TAG but no stage 228 export exists yet"; exit 1; }
    remote "test ! -e $R/adni/stage236/score$SUF.json" || { echo "adni/stage236/score$SUF.json already exists"; exit 1; }
    for f in $FILES; do  # a later job must run the same scorer as the first
        theirs=$(remote "test -e $R/stage236/$f && sha256sum $R/stage236/$f | cut -c1-64 || true")
        if [ -n "$theirs" ] && [ "$theirs" != "$(sha256sum "$S/$f" | cut -c1-64)" ]; then
            echo "stage236/$f on the cluster differs from this one: the first job's scorer has changed"; exit 1
        fi
    done
else
    remote "test ! -e $R/adni/stage236 && test ! -e $R/stage236" \
        || { echo "adni/stage236 or stage236/ already exists on the cluster"; exit 1; }
fi
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login|unauthori' <<< "$jobs"; then
    echo "runai is not logged in"; exit 1
fi
if grep -qE "(^|[[:space:]])$JOB([[:space:]]|$)" <<< "$jobs"; then echo "a $JOB job already exists"; exit 1; fi
echo "checks passed: no stage 236 output and no $JOB job on the cluster; Run:ai is logged in"
run remote "mkdir -p $R/stage236 $R/adni/stage236 $R/adni/logs"
for f in $FILES; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage236/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage236/$f" | cut -c1-64)" ] \
            || { echo "$f did not copy intact"; exit 1; }
    fi
done
cmd="cd $REPO && bash $D/stage236/job_s236.sh $TAG >> $D/$LOG 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && { echo "dry run: nothing copied or submitted"; exit 0; }
echo "$(date '+%F %H:%M') submitted $JOB"
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null" || true)
    errors=$(remote "cat $R/$LOG $R/adni/stage236/logs/score$SUF.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|gate T fails|no export found|did not finish'" || true)
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring$SUF DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && { echo "the job reports an error"; break; }
    phase=$(phase_of "$JOB")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$S/logs"
for f in adni/stage236/score$SUF.json $LOG adni/stage236/logs/score$SUF.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$S/logs/
    [ "${f##*/}" = "score$SUF.json" ] && dest=$S/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f"; else echo "not copied ($n): $f"; fi
done
if [ -f "$S/score$SUF.json" ]; then
    "$PY" "$S/rescore236.py" rules "$S/score$SUF.json" --summary "$S/rules$SUF.txt"
fi
echo "$(date '+%F %H:%M') submit_s236.sh done"
