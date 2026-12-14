#!/bin/bash
# Stage 189's scoring in one CPU-only Run:ai job, once the training jobs have exported (rules in
# causal/stage189/NOTES.md): memorisation (stage 188's measure) and seed agreement (stage 184's a) for the uniform arm,
# stage 131's code-batch arm and the replica, plus each run's step-20,000 log lines. batches.py, memorisation.py and
# seed_stability.py beside this script. Only score.json, finals.txt and the logs (aggregates over subjects) are meant to
# leave the cluster.
#   bash out/burden_feasibility_20261102/stage189/job_s189_score.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage189
export PYTHONPATH=$D/stage189:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 189 scoring on $(hostname)"
python -c "import batches, memorisation, seed_stability as s
for m in (batches, memorisation, s):
    assert '/stage189/' in m.__file__, m.__file__
print('modules from stage189')"
: > "$O/finals.txt"
for run in adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2} adni_n4_96_uniform_predict1_c20_20k_j3_s{42,1,2} \
    adni_n4_96_codebatch_predict1_c20_20k_j3_r189_s42; do
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +20000 ' "$A/logs/$run.log" || true; } | cut -c1-200 | sed "s/^/$run: /" >> "$O/finals.txt"
    fi
done
python "$D/stage189/batches.py" score "$O/score.json" --adni "$A" > "$O/logs/score.log" 2>&1
grep -E '^(loaded|rule S cell|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O/finals.txt" "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 189 scoring DONE"
