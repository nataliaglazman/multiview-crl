#!/bin/bash
# Stage 240 inside one CPU-only Run:ai job (rules in causal/stage240/NOTES.md, with correction 1): score240.py over C
# (stage 131's three 2 mm 20-unit seeds), CV (stage 220's V100 seeds of the same recipe) and stage 150's 64-unit
# codes, with stage 188's split (memorisation.py, unchanged) and stage 187's readout (its modules on the cluster).
# Nothing per subject is written. Only score.json, rules.txt and the logs are meant to leave the cluster, each
# checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage240/job_s240.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage240
fail() { echo "$(date '+%F %T') stage 240 FAILED: $1"; exit 0; }
mkdir -p "$O/logs" || fail "cannot make $O"
echo "$(date '+%F %T') stage 240 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage240/score.json already exists"
# stage90/ holds the cluster's panel_check.py (K′'s LooKernel), chart_check.py and pool_check.py, which the PC keeps
# at the study root (byte-identical; submit_s240.sh checks every module the scorer loads)
export PYTHONPATH=$D/stage240:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONWARNINGS=ignore
python -c "import score240, core240, memorisation, batches, seed_stability, adni_anchors, own_parts, shared_measures
import code_to_code, recross, width, panel_check, residual
for m in (score240, core240, memorisation, batches, seed_stability):
    assert m.__file__.endswith('/stage240/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, own_parts, shared_measures, code_to_code, recross, width):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
assert residual.__file__.endswith('/burden_feasibility_20261102/residual.py'), residual.__file__
print('score240.py and its modules from stage240; the readout from stage187; panel_check from stage90; residual from the root')" \
    || fail "modules"
python "$D/stage240/score240.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
status=$?
grep -E '^(loaded|gate|split|anatomy|held-out only|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
[ -s "$O/score.json" ] || fail "score240.py exited with status $status and wrote no score.json"
grep -q '^SCORE' "$O/logs/score.log" || fail "score240.py exited with status $status before the end (see logs/score.log)"
python "$D/stage240/score240.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 240 DONE"
exit 0
