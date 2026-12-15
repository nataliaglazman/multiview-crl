#!/bin/bash
# Stages 205 and 206 scoring (rules in causal/stage205/NOTES.md and causal/stage206/NOTES.md): one CPU job,
# remedies.py score over C (stage 131), N, W, D (stage 205) and R (stage 206). Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage205/job_s205_score.sh
# Writes adni/stage205/score.json and finals.txt (aggregates only); refuses if any file it wrote holds a subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage205
export PYTHONPATH=$D/stage205:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stages 205 and 206 scoring on $(hostname)"
python -c "import remedies, batches, memorisation, seed_stability, retrain, width, adni_anchors, own_parts, shared_measures
for m in (remedies, batches, memorisation, seed_stability):
    assert m.__file__.endswith('/stage205/' + m.__name__ + '.py'), m.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('remedies.py and its modules from stage205; the readout from stage187')"
: > "$O/finals.txt"
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_{,bscale05_,wd01_,hdrop02_,recon_}s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
python "$D/stage205/remedies.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|rule S cell|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stages 205 and 206 scoring DONE"
