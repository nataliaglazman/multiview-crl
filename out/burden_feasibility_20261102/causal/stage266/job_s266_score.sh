#!/bin/bash
# Stage 266 scoring (rules in causal/stage266/NOTES.md): one CPU job. score266.py score reads E512 (stage 251), the two
# arms EM and ES (this stage) and their step-10,000 exports, and ae512 (stage 175, gate A); score266.py edges writes the
# described share of brain voxels the moves push out of the box. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage266/job_s266_score.sh
# Writes adni/stage266/score.json, edges.json and finals.txt (aggregates only); refuses if any file it wrote holds a
# subject ID. Stage 251's job_s251_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage266
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 266 scoring on $(hostname)"
# The measures: stage 260 S's seeds260.py with stage 222's memorisation.py and seed_stability.py; stage 251's
# score251.py with stage 187's readout. This stage's folder comes after the root so that every other import resolves as
# in stages 251 and 260.
SCORE_PATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage266:out/regional_pilot_20261028/shim:.
PYTHONPATH=$SCORE_PATH python -c "import score266, seeds260, memorisation, seed_stability, score251
import retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
assert score266.__file__.endswith('/stage266/score266.py'), score266.__file__
assert seeds260.__file__.endswith('/stage260/seeds260.py'), seeds260.__file__
for m in (memorisation, seed_stability):
    assert m.__file__.endswith('/stage222/' + m.__name__ + '.py'), m.__file__
assert score251.__file__.endswith('/stage251/score251.py'), score251.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('score266 from stage266; seeds260 from stage260; memorisation and seed_stability from stage222; score251 from '
      'stage251; the readout from stage187')"
: > "$O/finals.txt"
# The arms: each job's GPU and the step 0, 50, 10,000 and 20,000 lines (gate L); E512's, for the described lines.
for arm in M S; do
    case "$arm" in M) TAG=augmod ;; S) TAG=augstr ;; esac
    for s in 42 1 2; do
        run=adni_n4_96_codebatch_predict0_c512_20k_aeenc_${TAG}_s$s
        if [ -f "$A/logs/stage266_${arm}_s$s.log" ]; then
            { grep -E '^gpu ' "$A/logs/stage266_${arm}_s$s.log" | tail -n 1 || true; } | cut -c1-120 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +(0|50|10000|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
            { grep -E '^(residual recomputed|augmentation per row)' "$A/logs/$run.log" || true; } | cut -c1-300 \
                | sed "s/^/$run: /" >> "$O/finals.txt"
        fi
    done
done
for s in 42 1 2; do
    run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(50|20000) ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-200 \
            | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
PYTHONPATH=$D/stage266:$D:out/regional_pilot_20261028/shim:. python "$D/stage266/score266.py" edges "$O/edges.json" \
    --adni "$A" > "$O/logs/edges.log" 2>&1
grep -E '^EDGES' "$O/logs/edges.log" | cut -c1-300 || true
PYTHONPATH=$SCORE_PATH python "$D/stage266/score266.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|memorisation|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/edges.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 266 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 266 scoring DONE"
