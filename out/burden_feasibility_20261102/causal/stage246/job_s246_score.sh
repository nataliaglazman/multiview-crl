#!/bin/bash
# Stage 246 scoring (rules in causal/stage246/NOTES.md, written 17 Dec before any of its runs): score246.py over B (the
# step-20,000 exports, the rules), B50 (step 50,000, one way), CV (stage 220's V100 seeds, the reference), C (stage
# 131's, gate G) and H (stage 233's half), with stage 188's split (memorisation.py, unchanged), stage 187's readout
# (its modules on the cluster) and the cohort readability from export246.py --extra-codes; then the rules. CPU only,
# not h1-h3, submitted only after the user's OK:
#   bash out/burden_feasibility_20261102/stage246/job_s246_score.sh [early]
# early (NOTES.md, 17 Dec about 16:35): the same scoring while B still trains, from job_early246.sh's step-20,000
# exports, into adni/stage246/early/ (step 50,000 reads "missing; not read").
# Writes adni/stage246/score.json, finals.txt, rules.txt and rules.json (aggregates only); a file holding anything
# shaped like a subject ID fails the job. The job always exits 0 (Run:ai retries a non-zero exit silently); its last
# line says DONE or FAILED. Stage 233's job_s233_score.sh and stage 240's job_s240.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
WHERE=${1:-final}
TAG=""; [ "$WHERE" = early ] && TAG=" early"
finish() { echo "$(date '+%F %T') stage 246 scoring$TAG $1"; exit 0; }
case "$WHERE" in final) W=$O ;; early) W=$O/early ;; *) finish "FAILED: unknown mode '$WHERE'" ;; esac
mkdir -p "$O/logs" "$W/logs" || finish "FAILED: cannot make $W/logs"
if [ "$WHERE" = early ]; then
    for s in 42 1 2; do
        [ -f "$O/exports_20k_early/adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s${s}_step20k.npz" ] \
            || finish "FAILED: no early step-20,000 export for s$s"
    done
fi
echo "$(date '+%F %T') stage 246 scoring on $(hostname); $(nproc) CPUs visible"
[ -e "$W/score.json" ] && finish "FAILED: $W/score.json already exists"
# stage90/ holds the cluster's panel_check.py (K′'s LooKernel), which the PC keeps at the study root (byte-identical)
export PYTHONPATH=$D/stage246:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16 PYTHONWARNINGS=ignore
python -c "import score246, core246, core240, batches, memorisation, seed_stability, recon_check
import adni_anchors, own_parts, shared_measures, code_to_code, recross, width, panel_check, sklearn
for m in (score246, core246, core240, batches, memorisation, seed_stability, recon_check):
    assert m.__file__.endswith('/stage246/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, own_parts, shared_measures, code_to_code, recross, width):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('score246.py and its modules from stage246; the readout from stage187; panel_check from stage90')" \
    || finish "FAILED: modules"
: > "$W/finals.txt"
# B: the step 50, 20,000 and 50,000 lines and the line naming its extra bank (gates E and L); CV and C: step 20,000
# (described)
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s$s
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(50|20000|50000) |^extra bank: ' "$A/logs/$run.log" | grep -v rebuilt || true; } \
            | cut -c1-400 | sed "s/^/$run: /" >> "$W/finals.txt"
    fi
    for run in adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$s adni_n4_96_codebatch_predict1_c20_20k_j3_s$s; do
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +20000 ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
                | sed "s/^/$run: /" >> "$W/finals.txt"
        fi
    done
done
python "$D/stage246/score246.py" score "$W/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --extra "$O/extra" > "$W/logs/score.log" 2>&1
status=$?
grep -E '^(loaded|new subjects|split|anatomy|cohorts|SCORE)' "$W/logs/score.log" | cut -c1-200 || true
[ -s "$W/score.json" ] || finish "FAILED: score246.py exited with status $status and wrote no score.json"
grep -q '^SCORE' "$W/logs/score.log" || finish "FAILED: score246.py exited with status $status before the end"
python "$D/stage246/score246.py" rules "$W/score.json" --gates "$O/extra/gates.json" \
    --counts "$O/extra/bank_counts.json" --finals "$W/finals.txt" --summary "$W/rules.txt" > "$W/logs/rules.log" 2>&1 \
    || finish "FAILED: rules (see $W/logs/rules.log)"
for f in "$W/score.json" "$W/finals.txt" "$W/rules.txt" "$W/rules.json" "$W/logs/score.log" "$W/logs/rules.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}' "$f"; then
        finish "FAILED: $f holds something shaped like a subject ID"
    fi
done
finish DONE
