#!/bin/bash
# Stage 255 inside one CPU-only Run:ai job (rules in causal/stage255/NOTES.md): score255.py over C (stage 131's three
# 2 mm 20-unit seeds) and CV (stage 220's V100 seeds), with stage 188's split (stage240/memorisation.py, unchanged),
# stage 240's readout (stage240/core240.py) and stage 187's modules, including adni_audit.py for the acquisition labels
# and stage 106's audit. Nothing per subject is written. Only score.json, rules.txt and the logs are meant to leave the
# cluster, each checked for a subject ID first. The job always exits 0; its last line says DONE or FAILED.
#   bash out/burden_feasibility_20261102/stage255/job_s255.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage255
fail() { echo "$(date '+%F %T') stage 255 FAILED: $1"; exit 0; }
mkdir -p "$O/logs" || fail "cannot make $O"
echo "$(date '+%F %T') stage 255 on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && fail "adni/stage255/score.json already exists"
# stage90/ holds the cluster's panel_check.py (K′'s LooKernel), which the PC keeps at the study root (byte-identical;
# submit_s255.sh checks every module the scorer loads)
export PYTHONPATH=$D/stage255:$D/stage240:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONWARNINGS=ignore
python -c "import score255, core255, core240, memorisation, batches, seed_stability, adni_anchors, adni_audit
import own_parts, shared_measures, code_to_code, recross, width, panel_check, residual
for m in (score255, core255):
    assert m.__file__.endswith('/stage255/' + m.__name__ + '.py'), m.__file__
for m in (core240, memorisation, batches, seed_stability):
    assert m.__file__.endswith('/stage240/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, adni_audit, own_parts, shared_measures, code_to_code, recross, width):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
assert residual.__file__.endswith('/burden_feasibility_20261102/residual.py'), residual.__file__
print('score255.py and core255.py from stage255; the split and stage 240 readout from stage240; stage 187 modules; '
      'panel_check from stage90; residual from the root')" \
    || fail "modules"
python "$D/stage255/score255.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --jobs 16 > "$O/logs/score.log" 2>&1
status=$?
grep -E '^(loaded|acquisition|split|A_none|gate|A_fold|A_tgt|A_both|arms|rule|SCORE)' "$O/logs/score.log" | cut -c1-220 || true
[ -s "$O/score.json" ] || fail "score255.py exited with status $status and wrote no score.json"
grep -q '^SCORE' "$O/logs/score.log" || fail "score255.py exited with status $status before the end (see logs/score.log)"
python "$D/stage255/score255.py" rules "$O/score.json" --summary "$O/rules.txt" > /dev/null || fail "rules"
for f in "$O/score.json" "$O/rules.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then fail "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') stage 255 DONE"
exit 0
