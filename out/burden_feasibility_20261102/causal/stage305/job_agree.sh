#!/bin/bash
# Stage 305, seed agreement per parcel: one CPU job after the scoring job (plan: causal/stage305/NOTES.md, 22 Dec). Reads the
# joined codes and three earlier stages' exports; writes only aggregates, and refuses if one holds a subject ID. Always
# exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage305/job_agree.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage305
stop() { echo "$(date '+%F %T') AGREEMENT FAILED: $*"; exit 0; }
for pair in stage305/agree305.py:280a4b67e333 stage305/score305.py:2eef42049537 stage222/seed_stability.py:daf32adad324 \
    stage288/score288.py:ad4a01d71ae4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=$D/stage305:$D/stage222:$D/stage288:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 305 seed agreement on $(hostname)"
python -c "import seed_stability, score288
for m, s in ((seed_stability, 222), (score288, 288)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
python "$D/stage305/agree305.py" measure "$O/agree.json" "$A" > "$O/logs/agree.log" 2>&1 \
    && grep -q '^MEASURED' "$O/logs/agree.log" || stop "measure: $(tail -n 1 "$O/logs/agree.log" | cut -c1-200)"
grep -E '^(people|check|C32|C512|joined)' "$O/logs/agree.log" | cut -c1-200
for f in "$O/agree.json" "$O/logs/agree.log"; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') AGREEMENT DONE"
