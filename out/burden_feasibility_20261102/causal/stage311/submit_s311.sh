#!/bin/bash
# Stage 311 submission (rules in causal/stage311/NOTES.md). The user's OK for this one CPU job, 22 Dec: "yes, write the
# rules and run it on the saved codes". Checks everything first (the tests, the simulation's f and L written in NOTES.md
# with gate N passing, every module and input on the cluster, no stage 311 folder or job), copies the three files, submits
# burden-s311 and starts wait_s311.sh. Stage 287's submit_s287.sh, adapted.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage311/submit_s311.sh      # checks only
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage311
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
(cd $S && PYTHONPATH=.:../stage207 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore \
    PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest -b test_split311 > tests.log 2>&1) || { tail -30 $S/tests.log; echo "stage 311's tests fail"; exit 1; }
echo "the tests pass on the PC: $(tail -3 $S/tests.log | tr '\n' ' ')"
read -r f line < <("$PY" -c "import json, sys
d = json.load(open(sys.argv[1]))
assert d['gate_N'] is True, d
print(f\"{d['f']:.4f} {d['L']:.4f}\")" "$S/sim_summary.json") || { echo "the simulation is not complete, or gate N fails"; exit 1; }
grep -q "f = $f, L = $line" "$S/NOTES.md" || { echo "NOTES.md does not record f = $f, L = $line"; exit 1; }
echo "the simulation: f = $f, L = $line, gate N passes; recorded in NOTES.md"
for p in "score311.py SCORE_SHA" "split311.py SPLIT_SHA"; do
    set -- $p
    grep -q "^$2=$(sha256sum $S/$1 | cut -c1-12)$" $S/job_s311.sh || { echo "job_s311.sh does not name this $1"; exit 1; }
done
bash -n $S/job_s311.sh
pins=$(sed -n 's/^check \$D\/\([^ ]*\) \([0-9a-f]\{12\}\)$/\1 \2/p' $S/job_s311.sh)
wrong=$(remote "cd $R && while read -r p h; do [ \"\$(sha256sum \$p | cut -c1-12)\" = \$h ] || echo \$p; done" <<< "$pins")
[ -z "$wrong" ] || { echo "not the pinned file on the cluster: $wrong"; exit 1; }
echo "$(wc -l <<< "$pins") pinned modules on the cluster are the expected ones"
for f in score311.py split311.py; do
    remote "test ! -e $R/$f && test ! -e $R/stage90/$f" || { echo "$f sits where the job would import it first"; exit 1; }
done
need=$(PYTHONPATH=$S "$PY" -c "import score311 as Z
print(' '.join(str(Z.path_of('.', n, s)) for n in Z.UNITS for s in Z.X.SEEDS))")
for v in t1 flair; do for k in train val test; do need="$need bank_n4_192/${k}_$v.npy"; done; done
need="$need bank_n4_192/train_ids.npy bank_n4_192/val_ids.npy bank_n4_192/test_ids.npy stage105/anchors.csv"
need="$need stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv"
need="$need stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables"
need="$need stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"
missing=$(remote "cd $R/adni && for f in $need; do test -e \$f || echo \$f; done")
[ -z "$missing" ] || { echo "missing on the cluster: $missing"; exit 1; }
echo "$(wc -w <<< "$need") inputs are on the cluster"
remote "test ! -e $R/adni/stage311/score.json" || { echo "adni/stage311/score.json already exists"; exit 1; }
jobs=$(remote "runai training standard list --project nglazman 2>&1") || { echo "runai cannot list jobs: $jobs"; exit 1; }
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$jobs"; then echo "runai is not logged in"; exit 1; fi
JOB=${JOB:-burden-s311}
if grep -qE "^ *$JOB " <<< "$jobs"; then echo "a $JOB job already exists"; exit 1; fi
echo "checks passed"
run remote "mkdir -p $R/stage311 $R/adni/stage311/logs $R/adni/logs"
for f in job_s311.sh score311.py split311.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage311/$f"
    if [ "${DRY:-0}" != 1 ]; then
        [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage311/$f" | cut -c1-64)" ] || { echo "$f did not copy"; exit 1; }
    fi
done
cmd="cd $REPO && bash $D/stage311/job_s311.sh > $D/adni/logs/stage311.log 2>&1"
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 0 \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
if [ "${DRY:-0}" != 1 ]; then
    JOB=$JOB setsid nohup bash "$S/wait_s311.sh" > "$S/wait.log" 2>&1 < /dev/null &
    echo $! > "$S/wait.pid"
    echo "submitted $JOB; wait_s311.sh (PID $(cat "$S/wait.pid")) is watching"
fi
