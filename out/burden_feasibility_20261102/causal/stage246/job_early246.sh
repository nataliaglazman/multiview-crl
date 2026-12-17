#!/bin/bash
# Stage 246, early read (NOTES.md, 17 Dec about 16:35; the user: "Read step 20k early"): B's step-20,000 exports while
# its training continues, built as job_train246.sh builds them at the end. For each seed: the folder runs/<B>_step20k
# (the run's report.json, which already holds its arguments and extra-bank record, and model_20000.pt as model.pt),
# export246.py's step-20,000 export, and the extra codes of B at step 20,000 and of CV's model of the same seed. Outputs
# go where the scorer reads them; frozen copies go to exports_20k_early/ and extra_codes_early/ (the end of training
# exports again, over the first set). A CPU job, not on h1-h3:
#   bash out/burden_feasibility_20261102/stage246/job_early246.sh
# The job always exits 0 (Run:ai retries a non-zero exit silently); its last line says DONE or FAILED.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
EXTRA=$O/extra/bank
MAIN_ROWS=1121
finish() { echo "$(date '+%F %T') stage 246 early $1"; exit 0; }
export PYTHONPATH=$D/stage246:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$O/exports_20k" "$O/extra_codes" "$O/exports_20k_early" "$O/extra_codes_early" \
    || finish "FAILED: cannot make the output folders"
echo "$(date '+%F %T') stage 246 early on $(hostname); $(nproc) CPUs; warm.py copy $(sha256sum $D/stage246/warm.py | cut -c1-12)"
python -c "import warm, extra246, export246
for m in (warm, extra246, export246):
    assert m.__file__.endswith('/stage246/' + m.__name__ + '.py'), m.__file__
print('warm, extra246 and export246 from stage246')" || finish "FAILED: modules"
read -r ROWS SHA < <(python -c "import json
g = json.load(open('$O/extra/gates.json'))
assert g['E']['pass'] and g['P']['pass']
print(g['E']['rows'], g['E']['sha256'])") || finish "FAILED: $O/extra/gates.json lacks passing gates P and E"
TOTAL=$((MAIN_ROWS + ROWS))
EXTRA_LINE="extra bank: $ROWS rows from $EXTRA (sha256 $SHA); training set $MAIN_ROWS + $ROWS = $TOTAL rows, order seed 246"
GAUGE="gauge recomputed over all $TOTAL training rows ($MAIN_ROWS of the bank, $ROWS extra; the bank's split alone has $MAIN_ROWS)"
for SEED in 42 1 2; do
    RUN=adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s$SEED
    CV=adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s$SEED
    LOG=$A/logs/$RUN.log
    K=$A/runs/${RUN}_step20k
    if [ -f "$O/exports_20k_early/${RUN}_step20k.npz" ] && [ -f "$O/extra_codes_early/$CV.npz" ]; then
        echo "s$SEED: exported early already"; continue
    fi
    [ -f "$A/runs/$RUN/model_20000.pt" ] || finish "FAILED: s$SEED has no model_20000.pt"
    last=$(grep -E '^step +[0-9]+ ' "$LOG" | tail -n 1 | awk '{print $2}')
    [ "${last:-0}" -ge 20500 ] || finish "FAILED: s$SEED's log is at step ${last:-?}, not past 20,500"
    grep -qxF "$EXTRA_LINE" "$LOG" || finish "FAILED: s$SEED's log does not name gate E's extra bank"
    rm -rf "$K" && mkdir -p "$K" || finish "FAILED: cannot make $K"
    python -c "import json, sys
r = json.load(open(sys.argv[1]))
assert r['extra_bank']['rows'] == $ROWS and r['extra_bank']['sha256'] == '$SHA', 'the report names another extra bank'
json.dump(r, open(sys.argv[2], 'w'), indent=1)" "$A/runs/$RUN/report.json" "$K/report.json" \
        || finish "FAILED: s$SEED's report.json (unreadable mid-write, or another extra bank)"
    cp "$A/runs/$RUN/model_20000.pt" "$K/model.pt" || finish "FAILED: cannot copy s$SEED's model_20000.pt"
    python -c "import torch, sys
s = torch.load(sys.argv[1], map_location='cpu')
assert int(s['step']) == 20000, s['step']
print('checkpoint step', s['step'])" "$K/model.pt" || finish "FAILED: s$SEED's model_20000.pt is not step 20,000"
    python "$D/stage246/export246.py" "$O/exports_20k" "$K" > "$O/logs/early_export20k_B_s$SEED.log" 2>&1
    [ -f "$O/exports_20k/${RUN}_step20k.npz" ] || finish "FAILED: no step-20,000 export for s$SEED"
    grep -qxF "$GAUGE" "$O/logs/early_export20k_B_s$SEED.log" || finish "FAILED: s$SEED's export did not use all training rows"
    python "$D/stage246/export246.py" --extra-codes "$O/extra_codes/${RUN}_step20k.npz" "$K" "$EXTRA" \
        > "$O/logs/early_extra_codes_B_s$SEED.log" 2>&1
    python "$D/stage246/export246.py" --extra-codes "$O/extra_codes/$CV.npz" "$A/runs/$CV" "$EXTRA" \
        > "$O/logs/early_extra_codes_CV_s$SEED.log" 2>&1
    for f in "$O/extra_codes/${RUN}_step20k.npz" "$O/extra_codes/$CV.npz"; do
        [ -f "$f" ] || finish "FAILED: no $f"
    done
    cp -p "$O/exports_20k/${RUN}_step20k.npz" "$O/exports_20k_early/" \
        && cp -p "$O/extra_codes/${RUN}_step20k.npz" "$O/extra_codes/$CV.npz" "$O/extra_codes_early/" \
        || finish "FAILED: cannot keep s$SEED's early copies"
    sha256sum "$O/exports_20k_early/${RUN}_step20k.npz" "$O/extra_codes_early/${RUN}_step20k.npz" \
        "$O/extra_codes_early/$CV.npz" | cut -c1-12,65- | sed "s|$O/||"
    echo "$(date '+%F %T') s$SEED exported at step 20,000"
done
finish DONE
