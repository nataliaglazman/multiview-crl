#!/bin/bash
# Stage 300's Run:ai submission (rules in causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result). Only
# after the user's OK. Checks first: the tests; all 14 masked banks written and copied (banks300.sh's log) and each
# cluster copy's manifest equal to the kept one; the trainer and every repo file it imports, and every repo file the
# bundler imports, the same on the cluster as on the PC; no stage 300 run, log, mark or job exists. Then copies the
# kept manifests, stage 277's bundle277.py (unchanged) and job300.sh into the cluster checkout and compares their
# checksums; submits 70 V100 jobs, seed 166's 14 first (burden-s300-g00-s166 ... burden-s300-g15-s170; the A100 nodes
# and h1-h3 excluded as in stages 288 and 293; 8 CPU cores each); starts wait300.sh, which copies seed 166 back for an
# early read and everything back for the full read.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage300/submit300.sh      # checks only, prints what it would do
# Stage 293's submit293.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage300
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
SEEDS="166 167 168 169 170"
NEW="g00 g01 g02 g03 g04 g05 g06 g07 g08 g11 g12 g13 g14 g15"
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
EXCLUDE="--exclude-node dgxa100-a --exclude-node dgxa100-b --exclude-node dgxa100-c --exclude-node dgxa100-d"
EXCLUDE="$EXCLUDE --exclude-node h1 --exclude-node h2 --exclude-node h3"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
same() { # LOCAL REMOTE
    local here there
    here=$(sha256sum "$1" | cut -c1-64)
    there=$(remote "sha256sum $2" | cut -c1-64)
    [ "$here" = "$there" ] || { echo "$2 is not the PC's $1 (${there:0:12} vs ${here:0:12})"; exit 1; }
}
closure() { # FILE: every repo file it imports (stage 267 first on the path), "sha256 relative/path" per line
    PYTHONPATH=$D/causal/stage267:$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 "$PY" - "$1" <<'EOF'
import hashlib, importlib.util, sys
from pathlib import Path
target = sys.argv[1]
sys.argv = [target]
spec = importlib.util.spec_from_file_location("target", target)
spec.loader.exec_module(importlib.util.module_from_spec(spec))
root = Path(".").resolve()
for mod in list(sys.modules.values()):
    f = getattr(mod, "__file__", None)
    if f and f.endswith(".py") and root in Path(f).resolve().parents and Path(f).resolve().exists():
        p = Path(f).resolve()
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(root))
EOF
}
cluster_path() { sed -e "s#^\([0-9a-f]* \)$D/causal/#\1$D/#"; } # "sha path" lines; the cluster keeps stage folders at the stage root
(cd $D && PYTHONPATH=.:../regional_pilot_20261028/shim:../.. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    "$PY" causal/stage300/test_rules300.py > /dev/null 2>&1) || { echo "stage 300's tests fail"; exit 1; }
echo "the tests pass on the PC"
grep -q "BANKS DONE" $S/logs/banks.log || { echo "banks300.sh has not finished"; exit 1; }
for p in $NEW; do
    [ -e $S/banks/manifest_$p.json ] || { echo "no kept manifest for $p"; exit 1; }
    same $S/banks/manifest_$p.json $R/bank_causal_nofield_fixedpos_$p/manifest.json
done
echo "all 14 masked banks are on the cluster with the kept manifests (their scans were compared when copied)"
[ "$(sha256sum $D/causal/stage267/warm.py | cut -c1-12)" = cee2a4d38d02 ] || { echo "the PC's stage267/warm.py changed"; exit 1; }
[ "$(sha256sum $D/causal/stage277/bundle277.py | cut -c1-12)" = 5d61926d4a48 ] || { echo "the PC's bundle277.py changed"; exit 1; }
[ "$(remote "sha256sum $R/stage267/warm.py" | cut -c1-12)" = cee2a4d38d02 ] || { echo "the cluster's stage267/warm.py is not cee2a4d38d02"; exit 1; }
[ "$(sha256sum $S/job300.sh | cut -c1-12)" = "$(grep -o 'job300.sh [0-9a-f]\{12\}' $S/NOTES.md | tail -n 1 | cut -c11-)" ] \
    || { echo "job300.sh is not the one NOTES.md names"; exit 1; }
for target in $D/causal/stage267/warm.py $D/causal/stage277/bundle277.py; do
    here=$(closure $target | grep -v " $D/causal/stage277/bundle277.py$" | cluster_path)
    [ "$(wc -l <<< "$here")" -ge 30 ] || { echo "the import list of $target looks short: $(wc -l <<< "$here") files"; exit 1; }
    there=$(remote "cd $REPO && sha256sum $(awk '{print $2}' <<< "$here" | tr '\n' ' ')" 2> /dev/null) || true
    differ=$(diff <(LC_ALL=C sort -k2 <<< "$here") <(sed 's/  / /' <<< "$there" | LC_ALL=C sort -k2) | grep '^[<>]' | awk '{print $3}' | sort -u) || true
    what="the trainer"; case $target in *bundle277.py) what="the bundler" ;; esac
    if [ -z "$differ" ]; then
        echo "$what and the $(wc -l <<< "$here") repo files it imports are the same on the cluster"
    elif [ "$differ" = "$D/bank.py" ] && [ "$what" = "the bundler" ]; then
        # the one known difference (gate W amendment, NOTES.md 19:25): the cluster's bank.py is the 24 Nov version,
        # without --lesion-position sections; the bundler reads only its CAUSAL_FACTORS and CAUSAL_EDGES
        tmp=$(mktemp -d)
        scp -q -o BatchMode=yes "$HOST:$R/bank.py" $tmp/bank_cluster.py
        PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" - $tmp/bank_cluster.py $D/bank.py <<'EOF' \
            || { rm -r $tmp; echo "the cluster's bank.py differs in what the bundler reads"; exit 1; }
import importlib.util, sys
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
a, b = load(sys.argv[1], "bank_cluster"), load(sys.argv[2], "bank_pc")
sys.exit(1 if any(getattr(a, k) != getattr(b, k) for k in ("CAUSAL_FACTORS", "CAUSAL_EDGES")) else 0)
EOF
        rm -r $tmp
        echo "$what and the $(wc -l <<< "$here") repo files it imports are the same on the cluster, but for bank.py: the cluster's is the 24 Nov version without --lesion-position sections; the CAUSAL_FACTORS and CAUSAL_EDGES the bundler reads are equal"
    else
        echo "the cluster's files imported by $target differ from the PC's: $differ"; exit 1
    fi
done
listing=$(remote "ls $R/runs $R/logs")
for s in $SEEDS; do
    for p in $NEW; do
        n=${P}_${p}_codebatch_predict0_c8_20k_s$s
        if grep -qE "^$n(\.log)?$" <<< "$listing"; then echo "$n exists on the cluster"; exit 1; fi
        [ ! -e "$D/runs/$n" ] && [ ! -e "$D/logs/$n.log" ] || { echo "$n exists on the PC"; exit 1; }
    done
done
remote "test ! -e $R/stage300/DONE_g00_s166 && test ! -e $R/stage300/preempted && test ! -e $R/stage300/bundles" \
    || { echo "the cluster's stage300/ holds a run's marks"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
if grep -qE "burden-s300-" <<< "$jobs"; then echo "a burden-s300 job already exists"; exit 1; fi
echo "checks passed; no stage 300 run, mark or job exists"
run remote "mkdir -p $R/stage300/logs $R/stage300/banks $R/stage277"
for p in $NEW; do run scp -q -o BatchMode=yes "$S/banks/manifest_$p.json" "$HOST:$R/stage300/banks/manifest_$p.json"; done
run scp -q -o BatchMode=yes "$D/causal/stage277/bundle277.py" "$HOST:$R/stage277/bundle277.py"
run scp -q -o BatchMode=yes "$S/job300.sh" "$HOST:$R/stage300/job300.sh"
if [ "${DRY:-0}" != 1 ]; then
    for p in $NEW; do same "$S/banks/manifest_$p.json" "$R/stage300/banks/manifest_$p.json"; done
    same "$D/causal/stage277/bundle277.py" "$R/stage277/bundle277.py"
    same "$S/job300.sh" "$R/stage300/job300.sh"
    echo "the kept manifests, bundle277.py and job300.sh copied"
fi
submit() { # NAME PARCEL SEED
    local cmd="cd $REPO && bash $D/stage300/job300.sh $2 $3 >> $D/stage300/logs/job_$2_s$3.log 2>&1"
    run remote "runai training standard submit $1 --project nglazman \
        --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm $EXCLUDE \
        --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 \
        --cpu-memory-request 16G --cpu-memory-limit 32G \
        --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
}
for s in $SEEDS; do
    for p in $NEW; do submit "burden-s300-$p-s$s" $p $s; done
done
if [ "${DRY:-0}" != 1 ]; then
    # started from memory (bash -c with the script's text), so a later change to wait300.sh cannot alter the watcher
    setsid nohup bash -c "$(cat $S/wait300.sh)" > $S/logs/wait.log 2>&1 < /dev/null &
    echo $! > $S/wait.pid
    echo "submitted 70 jobs; wait300.sh (PID $(cat $S/wait.pid)) is watching (log $S/logs/wait.log)"
fi
