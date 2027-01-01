#!/bin/bash
# Stage 316's Run:ai submission (rules: causal/stage316/NOTES.md). Only after the user's OK. Checks first: the scorer's tests; the
# job files are the ones NOTES.md names; the trainer, the loader and every repo file they import, stage 301's helpers and the four
# banks' manifests are the same on the cluster as on the PC; no stage 316 run, log, mark or job exists. Then copies job316.sh,
# codes316.py and the four manifests, compares checksums, submits 12 V100 jobs (burden-s316-g01-s166 ... burden-s316-g11-s168, seed
# 166's four first; the A100 nodes and h1-h3 excluded, 8 CPU cores each, as stage 300; up to 50 restarts, since Run:ai ends a job
# for good at its default limit), and starts wait316.sh.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage316/submit316.sh      # checks only, prints what it would do
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage316
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
PARCELS="g01 g05 g10 g11"
SEEDS="166 167 168"
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos
EXCLUDE=""
for n in dgxa100-a dgxa100-b dgxa100-c dgxa100-d h1 h2 h3; do EXCLUDE="$EXCLUDE --exclude-node $n"; done
refuse() { echo "REFUSED: $*"; exit 1; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
sha() { sha256sum "$1" | cut -c1-12; }
kept() { if [ "$1" = g10 ]; then echo $D/causal/stage293/banks/g10.manifest.json; else echo $D/causal/stage300/banks/manifest_$1.json; fi; }

PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore "$PY" $S/test_score316.py > /dev/null 2>&1 \
    || refuse "the scorer's tests fail"
echo "the scorer's tests pass"
for f in job316.sh codes316.py score316.py wait316.sh; do
    grep -q "$f.*$(sha $S/$f)" $S/NOTES.md || refuse "$f ($(sha $S/$f)) is not the one NOTES.md names"
done
echo "the job files are the ones NOTES.md names"
there=$(remote "cd $R && sha256sum stage301/warm.py stage301/run_resumable.sh stage301/resume301.py stage267/warm.py $(for p in $PARCELS; do echo bank_causal_nofield_fixedpos_$p/manifest.json; done | tr '\n' ' ')" | cut -c1-12 | tr '\n' ' ')
here=$({ sha $D/causal/stage301/warm.py; sha $D/causal/stage301/run_resumable.sh; sha $D/causal/stage301/resume301.py; sha $D/causal/stage267/warm.py
         for p in $PARCELS; do sha "$(kept $p)"; done; } | tr '\n' ' ')
[ "$here" = "$there" ] || refuse "the cluster's trainer, helpers or bank manifests differ: $there against $here"
echo "the trainer, stage 301's helpers, the loader and the four banks' manifests are the same on the cluster"
for target in causal/stage301/warm.py causal/stage267/warm.py; do
    list=$(PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=2 "$PY" - "$D/$target" <<'EOF'
import hashlib, importlib.util, sys
from pathlib import Path
target = sys.argv[1]
sys.argv = [target]
sys.path.insert(0, str(Path(target).parent))
spec = importlib.util.spec_from_file_location("target", target)
spec.loader.exec_module(importlib.util.module_from_spec(spec))
root = Path(".").resolve()
seen = {Path(f).resolve() for f in (getattr(m, "__file__", None) for m in list(sys.modules.values())) if f and f.endswith(".py")}
for p in sorted(seen | {Path(target).resolve()}):
    if root in p.parents and p.exists():
        print(hashlib.sha256(p.read_bytes()).hexdigest(), str(p.relative_to(root)).replace("/causal/stage", "/stage"))
EOF
)
    [ "$(wc -l <<< "$list")" -ge 30 ] || refuse "the import list of $target looks short: $(wc -l <<< "$list") files"
    other=$(remote "cd $REPO && sha256sum $(awk '{print $2}' <<< "$list" | tr '\n' ' ')" 2> /dev/null | sed 's/  / /') || true
    differ=$(diff <(LC_ALL=C sort <<< "$list") <(LC_ALL=C sort <<< "$other") | awk '/^[<>]/{print $3}' | sort -u) || true
    [ -z "$differ" ] || refuse "files imported by $target differ on the cluster: $differ"
    echo "$target and the repo files it imports ($(wc -l <<< "$list")) are the same on the cluster"
done
listing=$(remote "ls $R/runs $R/logs; ls $R/stage316 2> /dev/null || true")
grep -qE "${P}_g(01|05|10|11)_codebatch_predict0_c8_80k_s16[678]|^(DONE|FAILED)_" <<< "$listing" && refuse "a stage 316 run, log or mark exists on the cluster"
jobs=$(remote "runai training standard list --project nglazman 2>&1") || refuse "runai cannot list jobs: $jobs"
grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs" && refuse "runai is not logged in"
grep -q "burden-s316-" <<< "$jobs" && refuse "a burden-s316 job already exists"
echo "no stage 316 run, log, mark or job exists"
run remote "mkdir -p $R/stage316/logs $R/stage316/banks"
for f in job316.sh codes316.py; do run scp -q -o BatchMode=yes $S/$f "$HOST:$R/stage316/$f"; done
for p in $PARCELS; do run scp -q -o BatchMode=yes "$(kept $p)" "$HOST:$R/stage316/banks/manifest_$p.json"; done
if [ "${DRY:-0}" != 1 ]; then
    for f in job316.sh codes316.py; do [ "$(remote "sha256sum $R/stage316/$f" | cut -c1-12)" = "$(sha $S/$f)" ] || refuse "$f was not copied whole"; done
    for p in $PARCELS; do [ "$(remote "sha256sum $R/stage316/banks/manifest_$p.json" | cut -c1-12)" = "$(sha "$(kept $p)")" ] || refuse "$p's manifest was not copied whole"; done
    echo "copied; checksums match"
fi
for s in $SEEDS; do
    for p in $PARCELS; do
        cmd="cd $REPO && bash $D/stage316/job316.sh $p $s >> $D/stage316/logs/job_${p}_s$s.log 2>&1"
        run remote "runai training standard submit burden-s316-$p-s$s --project nglazman --image aicregistry:5000/nglazman:multiview-crl \
            --run-as-user --large-shm $EXCLUDE --gpu-devices-request 1 --cpu-core-request 8 --cpu-core-limit 16 --cpu-memory-request 16G \
            --cpu-memory-limit 32G --backoff-limit 50 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
    done
done
if [ "${DRY:-0}" != 1 ]; then
    mkdir -p $S/logs
    # started from memory (bash -c with the script's text), so a later change to wait316.sh cannot alter the watcher
    setsid nohup bash -c "$(cat $S/wait316.sh)" > $S/logs/wait.log 2>&1 < /dev/null &
    echo $! > $S/wait.pid
    echo "submitted 12 jobs; wait316.sh (PID $(cat $S/wait.pid)) is watching (log $S/logs/wait.log)"
fi
