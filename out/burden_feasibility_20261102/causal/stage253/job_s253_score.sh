#!/bin/bash
# Stage 253 scoring (rules in causal/stage253/NOTES.md, written 17 Dec before any of its runs): score253.py over G (the
# step-20,000 exports), CV (stage 220's V100 seeds, the reference) and C (stage 131's, gate G), with stage 188's split
# (memorisation.py, unchanged) and stage 187's readout (its modules on the cluster); then the rules. CPU only, not
# h1-h3; wait_s253.sh submits it when the three training jobs end:
#   bash out/burden_feasibility_20261102/stage253/job_s253_score.sh
# Writes adni/stage253/score.json, finals.txt, rules.txt and rules.json (aggregates only); a file holding anything
# shaped like a subject ID fails the job. The job always exits 0 (Run:ai retries a non-zero exit silently); its last
# line says DONE or FAILED. Stage 246's job_s246_score.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage253
finish() { echo "$(date '+%F %T') stage 253 scoring $1"; exit 0; }
mkdir -p "$O/logs" || finish "FAILED: cannot make $O/logs"
echo "$(date '+%F %T') stage 253 scoring on $(hostname); $(nproc) CPUs visible"
[ -e "$O/score.json" ] && finish "FAILED: adni/stage253/score.json already exists"
# stage90/ holds the cluster's panel_check.py (K′'s LooKernel), which the PC keeps at the study root (byte-identical)
export PYTHONPATH=$D/stage253:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16 PYTHONWARNINGS=ignore
python -c "import score253, core246, core240, batches, memorisation, seed_stability, recon_check
import adni_anchors, own_parts, shared_measures, code_to_code, recross, width, panel_check, sklearn
for m in (score253, core246, core240, batches, memorisation, seed_stability, recon_check):
    assert m.__file__.endswith('/stage253/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, own_parts, shared_measures, code_to_code, recross, width):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('score253.py and its modules from stage253; the readout from stage187; panel_check from stage90')" \
    || finish "FAILED: modules"
: > "$O/finals.txt"
# G: the step-50 and step-20,000 lines and every rebuild-gauge line (gates L and R); CV and C: step 20,000 (described)
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_20k_j3_regauge_s$s
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(50|20000) |^step +[0-9]+ rebuild gauge recomputed ' "$A/logs/$run.log" \
            | grep -v 'neighbourhoods rebuilt' || true; } | cut -c1-400 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
    for run in adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s adni_n4_96_codebatch_predict1_c20_20k_j3_s$s; do
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +20000 ' "$A/logs/$run.log" | grep -v 'neighbourhoods rebuilt' || true; } | cut -c1-240 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
    done
done
python "$D/stage253/score253.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
status=$?
grep -E '^(loaded|new subjects|split|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
[ -s "$O/score.json" ] || finish "FAILED: score253.py exited with status $status and wrote no score.json"
grep -q '^SCORE' "$O/logs/score.log" || finish "FAILED: score253.py exited with status $status before the end"
python "$D/stage253/score253.py" rules "$O/score.json" --finals "$O/finals.txt" --summary "$O/rules.txt" \
    > "$O/logs/rules.log" 2>&1 || finish "FAILED: rules (see $O/logs/rules.log)"
for f in "$O/score.json" "$O/finals.txt" "$O/rules.txt" "$O/rules.json" "$O/logs/score.log" "$O/logs/rules.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}' "$f"; then
        finish "FAILED: $f holds something shaped like a subject ID"
    fi
done
finish DONE
