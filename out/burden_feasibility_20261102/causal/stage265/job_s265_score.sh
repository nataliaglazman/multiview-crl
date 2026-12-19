#!/bin/bash
# Stage 265 scoring (rules in causal/stage265/NOTES.md): one CPU job, score265.py score over E512 (stage 251's exports)
# and the arms T, Tr, P and TP (this stage's), each with its step-10,000 export: held-out M under the old and wide
# readers (stage 187's modules, stage 260's reader functions), seed agreement and memorisation (stage 222's measures,
# stage 260's helpers), participation and raw held-out TwoNN. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage265/job_s265_score.sh
# Writes adni/stage265/score.json and finals.txt (aggregates only; the tail arms' tailshare files are already beside
# them); refuses if any of these holds a subject ID. Stage 251's job_s251_score.sh, adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage265
export PYTHONPATH=$D/stage265:$D/stage260:$D/stage251:$D/stage222:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 265 scoring on $(hostname)"
python -c "import score265, score260, score251, seeds260, seed_stability, memorisation, retrain, recross, width
import adni_anchors, own_parts, shared_measures, code_to_code, panel_check
assert score265.__file__.endswith('/stage265/score265.py'), score265.__file__
for m, stage in ((score260, 'stage260'), (seeds260, 'stage260'), (score251, 'stage251'), (seed_stability, 'stage222'),
                 (memorisation, 'stage222')):
    assert m.__file__.endswith(f'/{stage}/{m.__name__}.py'), m.__file__
for m in (retrain, recross, width, adni_anchors, own_parts, shared_measures, code_to_code):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('score265.py from stage265; the readers from stage260, stage187 and stage90; the seed measures from stage222')"
# Each arm's GPU, step 0, 50, 10,000 and 20,000 lines, the lines stating its change and its prediction-term counts
# (finals265.sh), for gates L and K and the described logs.
: > "$O/finals.txt"
for arm in T Tr P TP; do
    case "$arm" in
        T) run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tail ;;
        Tr) run=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_tailrun ;;
        P) run=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc ;;
        TP) run=adni_n4_96_codebatch_predict1_c512_20k_j3_aeenc_tail ;;
    esac
    for s in 42 1 2; do
        bash "$D/stage265/finals265.sh" "${run}_s$s" "$A/logs/${run}_s$s.log" "$A/logs/stage265_${arm}_s$s.log" \
            "0|50|10000|20000" >> "$O/finals.txt"
    done
done
python "$D/stage265/score265.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -aE '^(loaded|anatomy|memorisation|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log "$O"/tailshare/*.json; do
    [ -f "$f" ] || continue
    if grep -aqE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -aq '^SCORE' "$O/logs/score.log" || { echo "stage 265 scoring did not finish"; exit 1; }
echo "$(date '+%F %T') stage 265 scoring DONE"
