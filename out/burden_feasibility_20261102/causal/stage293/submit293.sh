#!/bin/bash
# Stage 293's move to Run:ai (rules in causal/stage293/NOTES.md, written 21 Dec 13:56 before any result; the user asked
# on 21 Dec to run the ten trainings on Run:ai instead of the PC). Only after the user's OK for this submission.
# Checks everything first: the tests and gate M on the PC; the trainer copy and every repo file it imports are the same
# on the cluster; the main bank's latents, lesion cells and graph are the same; no stage 293 run or job exists. Then
# copies the two masked banks (rsync, compressed; their latents, cells and graph stay relative links to the cluster's
# main bank) and job293.sh into the cluster checkout and compares every file's checksum with the PC's; submits ten V100
# training jobs (burden-s293-eg10-s166 ... burden-s293-eg09-s170; the A100 nodes and h1-h3 excluded as in stage 288;
# 8 CPU cores each); and starts wait293.sh, which copies the runs back when all ten are done and scores on the PC.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage293/submit293.sh      # checks only, prints what it would do
# Stage 288's submit_s288.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage293
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
SEEDS="166 167 168 169 170"
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
name() { if [ "$1" = eg10 ]; then echo "${P}_g10_codebatch_predict0_c8_20k_s$2"; else echo "${P}_g09_nb1999_codebatch_predict0_c8_20k_s$2"; fi; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
(cd $D && PYTHONPATH=.:../regional_pilot_20261028/shim:../.. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" causal/stage293/test_rules293.py > /dev/null 2>&1) || { echo "stage 293's tests fail"; exit 1; }
echo "the tests pass on the PC"
PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" $S/mask293.py check g09 g10 > /dev/null \
    || { echo "gate M fails on the PC"; exit 1; }
echo "gate M passes on the PC"
[ "$(sha256sum $D/causal/stage267/warm.py | cut -c1-12)" = cee2a4d38d02 ] || { echo "the PC's stage267/warm.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage267/warm.py" | cut -c1-12)" = cee2a4d38d02 ] || { echo "the cluster's stage267/warm.py is not cee2a4d38d02"; exit 1; }
[ "$(sha256sum $S/job293.sh | cut -c1-12)" = "$(grep -o 'job293.sh [0-9a-f]\{12\}' $S/NOTES.md | tail -n 1 | cut -c11-)" ] \
    || { echo "job293.sh is not the one NOTES.md names"; exit 1; }
# Every repo file the trainer imports, on the PC, against the cluster's copy at the same relative path.
closure=$(PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 "$PY" - <<'EOF'
import hashlib, importlib.util, sys
from pathlib import Path
sys.path.insert(0, "out/burden_feasibility_20261102/causal/stage267")
sys.argv = ["warm.py"]
spec = importlib.util.spec_from_file_location("warm", "out/burden_feasibility_20261102/causal/stage267/warm.py")
spec.loader.exec_module(importlib.util.module_from_spec(spec))
root = Path(".").resolve()
for mod in list(sys.modules.values()):
    f = getattr(mod, "__file__", None)
    if f and f.endswith(".py") and root in Path(f).resolve().parents and Path(f).resolve().exists():
        p = Path(f).resolve()
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(root))
EOF
)
[ "$(wc -l <<< "$closure")" -ge 30 ] || { echo "the import list looks short: $(wc -l <<< "$closure") files"; exit 1; }
there=$(remote "cd $REPO && sha256sum $(awk '{print $2}' <<< "$closure" | tr '\n' ' ')" 2> /dev/null) || true
[ "$(sort -k2 <<< "$closure")" = "$(sed 's/  / /' <<< "$there" | sort -k2)" ] \
    || { echo "the cluster's imported files differ from the PC's:"; diff <(sort -k2 <<< "$closure") <(sed 's/  / /' <<< "$there" | sort -k2) | head; exit 1; }
echo "the trainer and the $(wc -l <<< "$closure") repo files it imports are the same on the cluster"
LINKED="causal_adj.npy train_vox.npy train_zc.npy train_cells.npy val_vox.npy val_zc.npy val_cells.npy test_vox.npy test_zc.npy test_cells.npy"
here=$(cd $D/bank_causal_nofield_fixedpos && sha256sum $LINKED)
there=$(remote "cd $R/bank_causal_nofield_fixedpos && sha256sum $LINKED")
[ "$here" = "$there" ] || { echo "the cluster's main bank differs in its latents, cells or graph"; exit 1; }
echo "the main bank's latents, lesion cells and graph are the same on the cluster"
listing=$(remote "ls $R/runs $R/logs")
for arm in eg10 eg09; do
    for s in $SEEDS; do
        n=$(name $arm $s)
        if grep -qE "^$n(\.log)?$" <<< "$listing"; then echo "$n exists on the cluster"; exit 1; fi
        [ ! -e "$D/runs/$n" ] && [ ! -e "$D/logs/$n.log" ] || { echo "$n exists on the PC"; exit 1; }
    done
done
remote "test ! -e $R/stage293/DONE_eg10_s166 && test ! -e $R/stage293/preempted" || { echo "the cluster's stage293/ holds a run's marks"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s293-" <<< "$jobs"; then echo "a burden-s293 job already exists"; exit 1; fi
echo "checks passed; no stage 293 run or job exists"
run remote "mkdir -p $R/stage293/logs"
for p in g09 g10; do
    b=bank_causal_nofield_fixedpos_$p
    run rsync -a -z -e "ssh -o BatchMode=yes" "$D/$b/" "$HOST:$R/$b/"
    if [ "${DRY:-0}" != 1 ]; then
        files="manifest.json train_t1_04.npy train_flair.npy val_t1_04.npy val_flair.npy test_t1_04.npy test_flair.npy"
        here=$(cd $D/$b && sha256sum $files; for f in $LINKED; do echo "$f -> $(readlink $f)"; done; ls | LC_ALL=C sort)
        there=$(remote "cd $R/$b && sha256sum $files; for f in $LINKED; do echo \"\$f -> \$(readlink \$f)\"; done; ls | LC_ALL=C sort")
        [ "$here" = "$there" ] || { echo "the cluster's $b is not the PC's"; exit 1; }
        echo "$b copied: its six scans and manifest have the PC's checksums; its ten links are the PC's"
    fi
done
run scp -q -o BatchMode=yes "$S/job293.sh" "$HOST:$R/stage293/job293.sh"
if [ "${DRY:-0}" != 1 ]; then same "$S/job293.sh" "$R/stage293/job293.sh"; echo "job293.sh copied"; fi
submit() { # NAME ARM SEED
    local cmd="cd $REPO && bash $D/stage293/job293.sh $2 $3 >> $D/stage293/logs/job_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 16G --cpu-memory-limit 32G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for arm in eg10 eg09; do
    for s in $SEEDS; do submit "burden-s293-$arm-s$s" $arm $s; done
done
if [ "${DRY:-0}" != 1 ]; then
    # started from memory (bash -c with the script's text), so a later change to wait293.sh cannot alter the watcher
    setsid nohup bash -c "$(cat $S/wait293.sh)" > $S/logs/wait.log 2>&1 < /dev/null &
    echo $! > $S/wait.pid
    echo "submitted ten jobs; wait293.sh (PID $(cat $S/wait.pid)) is watching (log $S/logs/wait.log)"
fi
