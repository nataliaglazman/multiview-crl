#!/bin/bash
# Stage 315: submits the one CPU scoring job (rules in causal/stage315/NOTES.md), once the nine runs are done and stage 313 is
# scored and read. The user's OK of 22 Dec ("let's also train the matching autoencoders at 256, 128 and 64 if they don't
# exist") covers the nine runs; reading them needs this one short job. Checks everything first: the tests, the simulation's f
# and L written in NOTES.md with gate N passing at each width, every pinned module on the cluster, the runs, no earlier result.
# Stage 313's submit_score.sh, adapted.
#   DRY=1 bash out/burden_feasibility_20261102/causal/stage315/score/submit_score.sh      # checks only
# Exit 5: some runs, or stage 313's scoring, are not done. Exit 6: Run:ai's login has expired (only the user can renew it).
set -euo pipefail
cd "$(dirname "$0")/../../../../.."
D=out/burden_feasibility_20261102
HOST=${HOST:-aicheadnode}
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
S=$D/causal/stage315/score
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
JOB=burden-s315-score
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "$@"; }
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*" | tr -s ' '; else "$@"; fi; }
(cd $S && PYTHONPATH=.:../../stage313/score:../../stage311 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 \
    "$PY" -m unittest -b test_score315 > tests.log 2>&1) || { tail -30 $S/tests.log; echo "stage 315's tests fail"; exit 1; }
echo "tests: $(tail -3 $S/tests.log | tr '\n' ' ')"
for w in 256 128 64; do
    read -r f line < <("$PY" -c "import json, sys
d = json.load(open(sys.argv[1]))[sys.argv[2]]
assert d['gate_N'] is True, d
print(f\"{d['f']:.4f} {d['L']:.4f}\")" "$S/sim_summary.json" $w) || { echo "the simulation is not complete, or gate N fails at $w units"; exit 1; }
    grep -q "$w units: f = $f, L = $line" "$S/../NOTES.md" || { echo "NOTES.md does not record $w units: f = $f, L = $line"; exit 1; }
    echo "$w units: f = $f, L = $line, recorded in NOTES.md; gate N passes"
done
bash -n $S/job_score.sh
grep -q "score/score315.py $(sha256sum $S/score315.py | cut -c1-12)$" $S/job_score.sh || { echo "job_score.sh does not name this score315.py"; exit 1; }
state=$(remote "cd $R/adni && test -e stage315/score/score.json && echo has-result
for u in 256 128 64; do for s in 42 1 2; do test -e stage315/DONE_P\${u}_s\$s || echo waiting P\${u}_s\$s; done; done
test -e stage313/score/score.json || echo waiting for stage 313s scoring
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv stage281/score.json; do test -e \$f || echo missing \$f; done
runai training standard list --project nglazman 2>&1 | grep -i -E 'authentication failed|token has expired|runai login|^ *$JOB ' | head -3; echo end")
grep -q '^end$' <<< "$state" || { echo "the remote check did not finish"; exit 1; }
if grep -E '^(has-result|missing)' <<< "$state"; then echo "REFUSED: see above"; exit 1; fi
if grep -q "$JOB" <<< "$state"; then echo "a $JOB job already exists"; exit 1; fi
if grep -qiE 'authentication failed|token has expired|runai login' <<< "$state"; then echo "Run:ai's login has expired"; exit 6; fi
[ -s $D/causal/stage313/score/rules.json ] || state="waiting for stage 313s rules to be read
$state"
if grep '^waiting' <<< "$state"; then echo "not everything is done"; [ "${DRY:-0}" = 1 ] || exit 5; early=1; fi
# stage 313's own three files reach the cluster with its scoring job; before that, a dry run leaves them out
grep '^check \$D/' $S/job_score.sh | grep -v 'stage315/' | { [ -n "${early:-}" ] && grep -v 'stage313/' || cat; } | sed 's,^check \$D/,,' > /tmp/s315_pins.$$
wrong=$(remote "cd $R && while read -r p h; do [ \"\$(sha256sum \$p | cut -c1-12)\" = \$h ] || echo \$p; done" < /tmp/s315_pins.$$)
n=$(wc -l < /tmp/s315_pins.$$); rm -f /tmp/s315_pins.$$
[ -z "$wrong" ] || { echo "not the pinned file on the cluster: $wrong"; exit 1; }
echo "$n modules on the cluster are the checked ones"
echo "checks passed"
run remote "mkdir -p $R/stage315/score $R/adni/stage315/score/logs $R/adni/logs"
for f in job_score.sh score315.py; do
    run scp -q -o BatchMode=yes "$S/$f" "$HOST:$R/stage315/score/$f"
    [ "${DRY:-0}" = 1 ] || [ "$(sha256sum "$S/$f" | cut -c1-64)" = "$(remote "sha256sum $R/stage315/score/$f" | cut -c1-64)" ] || { echo "$f did not copy"; exit 1; }
done
cmd="cd $REPO && bash $D/stage315/score/job_score.sh >> $D/adni/logs/stage315_score.log 2>&1; exit 0"  # exit 0: a real failure is not tried again; a move is
run remote "runai training standard submit $JOB --project nglazman \
    --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --backoff-limit 20 \
    --exclude-node h1 --exclude-node h2 --exclude-node h3 \
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
    --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
echo "$(date '+%F %T') $JOB: ${DRY:+dry run, nothing }submitted"
