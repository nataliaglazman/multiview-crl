#!/bin/bash
# Stage 313: submits the one CPU scoring job (rules in causal/stage313/NOTES.md), once the twelve runs are done. The user's
# OK of 22 Dec covers the twelve runs and, from the offer it answered, one short CPU job for the fair cut on saved codes;
# this is that job. Checks everything first: the tests, the simulation's f and L written in NOTES.md with gate N passing, every
# pinned module on the cluster, the runs, no earlier result. Stage 311's submit_s311.sh, adapted.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage313/score/submit_score.sh      # checks only
# Exit 5: some runs are not done. Exit 6: Run:ai's login has expired (only the user can renew it).
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage313/score
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
JOB=burden-s313-score
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
(cd $S && PYTHONPATH=.:../../stage311 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 \
    "$PY" -m unittest -b test_score313 > tests.log 2>&1) || { tail -30 $S/tests.log; echo "stage 313's tests fail"; exit 1; }
echo "tests: $(tail -3 $S/tests.log | tr '\n' ' ')"
read -r f line < <("$PY" -c "import json, sys
d = json.load(open(sys.argv[1]))
assert d['gate_N'] is True, d
print(f\"{d['f']:.4f} {d['L']:.4f}\")" "$S/sim_summary.json") || { echo "the simulation is not complete, or gate N fails"; exit 1; }
grep -q "f = $f, L = $line" "$S/../NOTES.md" || { echo "NOTES.md does not record f = $f, L = $line"; exit 1; }
echo "f = $f, L = $line, recorded in NOTES.md; gate N passes"
bash -n $S/job_score.sh
for f in score313.py split313.py stop313.py; do
    grep -q "score/$f $(sha256sum $S/$f | cut -c1-12)$" $S/job_score.sh || { echo "job_score.sh does not name this $f"; exit 1; }
done
grep '^check \$D/' $S/job_score.sh | grep -v 'stage313/' | sed 's,^check \$D/,,' > /tmp/s313_pins.$$
wrong=$(remote "cd $R && while read -r p h; do [ \"\$(sha256sum \$p | cut -c1-12)\" = \$h ] || echo \$p; done" < /tmp/s313_pins.$$)
n=$(wc -l < /tmp/s313_pins.$$); rm -f /tmp/s313_pins.$$
[ -z "$wrong" ] || { echo "not the pinned file on the cluster: $wrong"; exit 1; }
echo "$n modules on the cluster are the checked ones"
state=$(remote "cd $R/adni && test -e stage313/score/score.json && echo has-result
for t in P1 R256 R128 R64; do for s in 42 1 2; do test -e stage313/DONE_\${t}_s\$s || echo waiting \${t}_s\$s; done; done
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage112b/demographics.csv stage112b/apoe.csv stage115/upenn_plasma.csv stage115/mmse.csv stage146/tables stage173/tables stage208/tables/ADNI_PICSLASHS_14Dec2026.csv stage281/score.json stage290/score.json bank_n4_192/test_ids.npy; do test -e \$f || echo missing \$f; done
runai training standard list --project nglazman 2>&1 | grep -i -E 'authentication failed|token has expired|runai login|^ *$JOB ' | head -3; echo end")
grep -q '^end$' <<< "$state" || { echo "the remote check did not finish"; exit 1; }
if grep -E '^(has-result|missing)' <<< "$state"; then echo "REFUSED: see above"; exit 1; fi
if grep -q "$JOB" <<< "$state"; then echo "a $JOB job already exists"; exit 1; fi
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$state"; then echo "Run:ai's login has expired"; exit 6; fi
if grep '^waiting' <<< "$state"; then echo "not all runs are done"; [ "${DRY:-0}" = 1 ] || exit 5; fi
echo "checks passed"
run remote "mkdir -p $R/stage313/score $R/adni/stage313/score/logs $R/adni/logs"
for f in job_score.sh score313.py split313.py stop313.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage313/score/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage313/score/$f" | cut -c1-64)" ] || { echo "$f did not copy"; exit 1; }
done
cmd="cd $REPO && bash $D/stage313/score/job_score.sh >> $D/adni/logs/stage313_score.log 2>&1; exit 0"  # exit 0: a real failure is not tried again; a move is
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 20 \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$(date '+%F %T') $JOB: ${DRY:+dry run, nothing }submitted"
