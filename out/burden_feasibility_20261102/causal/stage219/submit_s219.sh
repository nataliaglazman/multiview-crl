#!/bin/bash
# Stage 219 submission (rules in causal/stage219/NOTES.md). Only after the user's OK. Checks (the tests, the modules'
# checksums, the simulation's margin and checks, the nine codes on the cluster), copies the scorer into the checkout's
# stage219/ (checksums checked), submits one CPU job (burden-s219), waits for it, copies back the aggregates (checked for
# subject IDs) and reads the rules into causal/stage219/rules.txt.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage219/submit_s219.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage219
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" -m unittest -q "$S/test_recon_check.py" > /dev/null 2>&1 || { echo "test_recon_check.py fails"; exit 1; }
echo "the tests pass on the PC"
[ "$(sha256sum $S/batches.py | cut -c1-12)" = 101e156ede24 ] || { echo "batches.py is not stage 189's"; exit 1; }
[ "$(sha256sum $S/seed_stability.py | cut -c1-12)" = daf32adad324 ] || { echo "seed_stability.py is not stage 184's"; exit 1; }
[ "$(sha256sum $S/memorisation.py | cut -c1-12)" = ae0cecd5ed06 ] || { echo "memorisation.py is not stage 188's"; exit 1; }
"$PY" -c "import json, sys; s = json.load(open('$S/sim.json')); sys.exit(0 if s['checks']['passes'] else 1)" \
    || { echo "sim.json is missing or its checks fail: rule H is not ready"; exit 1; }
echo "the simulation's checks pass (m_H $("$PY" -c "import json; print(round(json.load(open('$S/sim.json'))['margin']['m_H'], 4))"))"
need=""
for s in 42 1 2; do
    need="$need stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$s.npz"
    need="$need stage206/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_recon_s$s.npz stage157/ae96_u20_s$s/trained.npz"
done
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
remote "test ! -e $R/adni/stage219 && test ! -e $R/stage219" || { echo "adni/stage219 or stage219/ already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -q "burden-s219" <<< "$jobs"; then echo "a burden-s219 job already exists"; exit 1; fi
echo "checks passed: the nine codes are on the cluster; no stage 219 folder or job"
run remote "mkdir -p $R/stage219 $R/adni/stage219 $R/adni/logs"
for f in recon_check.py batches.py seed_stability.py memorisation.py job_s219.sh; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage219/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(sha256sum $S/$f | cut -c1-64)" = "$(remote "sha256sum $R/stage219/$f" | cut -c1-64)" ] \
            || { echo "$f did not copy intact"; exit 1; }
    fi
done
cmd="cd $REPO && bash $D/stage219/job_s219.sh > $D/adni/logs/stage219.log 2>&1"
run remote "runai training standard submit burden-s219 --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
[ "${DRY:-0}" = 1 ] && exit 0
echo "$(date '+%F %H:%M') submitted burden-s219"
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage219.log 2> /dev/null")
    echo "$(date '+%F %H:%M') $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:100}")"
    case "$last" in *"scoring DONE"*) break ;; esac
    if remote "grep -qE 'Traceback|holds a subject ID|gate T fails|did not finish' $R/adni/logs/stage219.log \
        $R/adni/stage219/logs/score.log 2> /dev/null"; then echo "the job reports an error"; break; fi
done
mkdir -p "$S/logs"
for f in adni/stage219/score.json adni/logs/stage219.log adni/stage219/logs/score.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$S/logs/; [ "${f##*/}" = score.json ] && dest=$S/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f"; else echo "not copied ($n): $f"; fi
done
if [ -f "$S/score.json" ]; then
    PYTHONPATH=$S:$D:out/regional_pilot_20261028/shim:. "$PY" "$S/recon_check.py" rules "$S/score.json" \
        --sim "$S/sim.json" --summary "$S/rules.txt"
fi
echo "$(date '+%F %H:%M') submit_s219.sh done"
