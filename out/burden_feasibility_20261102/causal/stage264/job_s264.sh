#!/bin/bash
# Stage 264 inside a Run:ai job (rules in causal/stage264/NOTES.md): one CPU job, no GPU. Reads stage 218's three
# 160,000-step exports, stage 213's three untrained twins, the bank's ids and stage 221's report; writes
# adni/stage264/score.json and rules.txt. Only those two and the log are meant to leave, each checked for a subject ID
# first. The job always exits 0, so Run:ai never reruns it; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage264/job_s264.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
C=$D/stage264
O=$A/stage264
fail() { echo "$(date '+%F %T') stage 264 FAILED: $1"; exit 0; }
echo "$(date '+%F %T') stage 264 on $(hostname); $(nproc) CPUs visible"
export PYTHONPATH=$C:$D/stage257:$D/stage254:$D/stage221:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O" || fail "cannot make adni/stage264"
python -c "import score264, core257, core254, score221, adni_width, chart_check
for m, k in ((score264, 264), (core257, 257), (core254, 254), (score221, 221), (adni_width, 221), (chart_check, 221)):
    assert f'/stage{k}/' in m.__file__, (m.__name__, m.__file__)
assert score264.STAGE == 264 and score264.reader_digest() == score264.READER_SHA
assert chart_check.AGREE == 0.5 and chart_check.NULL_DRAWS == 200 and chart_check.RIDGE == 1e-3
import joblib, numpy, sklearn
print('modules as expected; numpy', numpy.__version__, 'scikit-learn', sklearn.__version__, 'joblib', joblib.__version__)" \
    || fail "modules"
[ -e "$O/score.json" ] && fail "adni/stage264/score.json already exists"
python "$C/score264.py" run "$O/score.json" --bank "$A/bank_n4_96" --trained "$A/stage218/exports" \
    --twins "$A/stage213/exports" --stage221 "$A/stage221/score.json" --jobs 16
status=$?
[ -s "$O/score.json" ] || fail "score264.py exited with status $status and wrote no report"
if [ "$status" != 0 ] && ! grep -q '"stopped"' "$O/score.json"; then fail "score264.py exited with status $status"; fi
grep -q '"stopped"' "$O/score.json" && echo "$(date '+%F %T') stage 264 stops on a gate"
python "$C/score264.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 264 DONE"
exit 0
