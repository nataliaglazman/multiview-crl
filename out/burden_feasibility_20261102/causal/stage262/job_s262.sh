#!/bin/bash
# Stage 262 (rules in causal/stage262/NOTES.md, written 18 Dec 12:34 before any code or result): one CPU job. Exports
# E512's three seeds for the bank and stage 246's extra bank (export262.py, gate X against stage 251's exports), then
# score262.py score: gate G, the curves, the cohorts, the noise and the worlds. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage262/job_s262.sh
# Writes adni/stage262/codes/ (per-person codes: they stay on the cluster; each seed's .json holds gate X) and
# adni/stage262/score.json (aggregates). A seed whose .json exists is done and skipped; a lone .npz (a pod moved
# mid-export) is moved to adni/stage262/preempted/ and the seed exported again. Refuses if a JSON or log holds a
# subject ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage262
SHIM=out/regional_pilot_20261028/shim
PX=$D/stage262:$D/stage228:$D/stage90:$D:$SHIM:.
PS=$D/stage262:$D/stage244:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
mkdir -p "$O/logs" "$O/codes"
echo "$(date '+%F %T') stage 262 on $(hostname)"
PYTHONPATH=$PX python -c "import export262, warm, export228, code_audit
assert export262.__file__.endswith('/stage262/export262.py'), export262.__file__
assert warm.__file__.endswith('/stage228/warm.py') and code_audit.warm is warm, warm.__file__
assert export228.__file__.endswith('/stage228/export228.py'), export228.__file__
print('export: export262.py from stage262, stage 228 warm.py and export228.py')"
PYTHONPATH=$PS python -c "import score262, score244
assert score262.__file__.endswith('/stage262/score262.py'), score262.__file__
assert score244.__file__.endswith('/stage244/score244.py') and score244.AP.__file__.endswith('/stage107/adni_purepy.py')
print('score: score262.py from stage262, stage 244 score244.py, stage 107 adni_purepy.py')"
for s in 42 1 2; do
    RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s$s
    OUT=$O/codes/E512_s$s.npz
    if [ -f "${OUT%.npz}.json" ]; then echo "seed $s: already exported"; continue; fi
    if [ -e "$OUT" ]; then
        P=$O/preempted/$(date +%m%d_%H%M%S)_s$s
        mkdir -p "$P" && mv "$OUT" "$P/"
        echo "$(date '+%F %T') seed $s had a partial export (a moved pod): moved to $P"
    fi
    PYTHONPATH=$PX python "$D/stage262/export262.py" "$OUT" "$A/runs/$RUN" "$A/stage251/exports/$RUN.npz" \
        "$A/stage246/extra/bank" > "$O/logs/export_s$s.log" 2>&1
    grep -E '^(GATE X|EXPORT DONE)' "$O/logs/export_s$s.log" | cut -c1-200 || true
done
PYTHONPATH=$PS python "$D/stage262/score262.py" score "$O/score.json" --adni "$A" --jobs 16 > "$O/logs/score.log" 2>&1
grep -E '^(gate G|E512|worlds|SCORE)' "$O/logs/score.log" | cut -c1-200 || true
for f in "$O/score.json" "$O"/codes/*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
grep -q '^SCORE' "$O/logs/score.log" || { echo "stage 262 did not finish"; exit 1; }
echo "$(date '+%F %T') stage 262 DONE"
