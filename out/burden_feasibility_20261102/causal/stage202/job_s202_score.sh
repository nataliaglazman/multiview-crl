#!/bin/bash
# Stage 202's scoring in one CPU-only Run:ai job, once the training jobs have exported (rules in
# causal/stage202/NOTES.md): memorisation (stage 188's measure) and seed agreement (stage 184's a) through stage 189's
# batches.py, and anatomy through stage 187's readout (whole table and the measures' own parts), for C (stage 131), T
# (stage 196, described) and Y, plus each run's step-20,000 log lines. remedies.py, batches.py, memorisation.py and
# seed_stability.py from stage202/; the readout's modules from the checkout's stage187/ (submit_s202.sh checks them).
# Only score.json, finals.txt and the logs (aggregates over subjects) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage202/job_s202_score.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage202
export PYTHONPATH=$D/stage202:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 202 scoring on $(hostname)"
python -c "import remedies, batches, memorisation, seed_stability, retrain, width, adni_anchors, own_parts, shared_measures
for m in (remedies, batches, memorisation, seed_stability):
    assert m.__file__.endswith('/stage202/' + m.__name__ + '.py'), m.__file__
for m in (retrain, width, adni_anchors, own_parts, shared_measures):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
print('remedies.py and its modules from stage202; the readout from stage187')"
: > "$O/finals.txt"
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2} adni_n4_96_codebatch_predict1_c20_20k_j3_tau03_s{42,1,2} \
    adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s{42,1,2}; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
python "$D/stage202/remedies.py" score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|rule S cell|anatomy|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 202 scoring DONE"
