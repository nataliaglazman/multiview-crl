#!/bin/bash
# Stage 246, interim read at step 40,000 (NOTES.md, 18 Dec 17:05; the user: "Yes, step 40k"). Described only, never a
# rule reading. For each B seed: runs/<B>_step40k (the run's report.json and model_40000.pt as model.pt) exported as
# job_early246.sh exports step 20,000, into adni/stage246/interim40k/exports/. Then score246.py, unchanged, over a
# folder of links (interim40k/root) where arm B (the rules) is this morning's frozen step-20,000 exports, the
# step-50,000 slot (B50) holds the step-40,000 exports, CV, C and H are their stages' exports and the extra codes are
# the early copies. Writes interim40k/score.json, finals.txt, rules.txt and rules.json (aggregates only). It touches
# nothing final246.sh, job_compare246.sh, job_s246_score.sh or the training jobs read or write. A CPU job, not on
# h1-h3:
#   bash out/burden_feasibility_20261102/stage246/job_interim246.sh
# The job always exits 0 (Run:ai retries a non-zero exit silently); its last line says DONE or FAILED.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage246
I=$O/interim40k
ROOT=$I/root
STEP=40000
MAIN_ROWS=1121
P1=adni_n4_96_codebatch_predict1
IDS='[0-9]{3}_S_[0-9]{3,5}|sub-[A-Za-z0-9]|ses-[A-Za-z0-9]|I[0-9]{5,}'
# this morning's frozen copies (pre/early.log)
declare -A EARLY=(
    [exports_20k_early/${P1}_c20_50k_j3_amigo_s42_step20k.npz]=42b6f239678e
    [extra_codes_early/${P1}_c20_50k_j3_amigo_s42_step20k.npz]=35e09c6db1b0
    [extra_codes_early/${P1}_c20_20k_j3_v100_s42.npz]=d5d7ef247c04
    [exports_20k_early/${P1}_c20_50k_j3_amigo_s1_step20k.npz]=5f79754fe53d
    [extra_codes_early/${P1}_c20_50k_j3_amigo_s1_step20k.npz]=4df70699c62e
    [extra_codes_early/${P1}_c20_20k_j3_v100_s1.npz]=294ce6dce2f3
    [exports_20k_early/${P1}_c20_50k_j3_amigo_s2_step20k.npz]=3e704e6bf841
    [extra_codes_early/${P1}_c20_50k_j3_amigo_s2_step20k.npz]=ded91cffb57d
    [extra_codes_early/${P1}_c20_20k_j3_v100_s2.npz]=affb5833e65a
)
finish() { echo "$(date '+%F %T') stage 246 interim40k $1"; exit 0; }
EXPORT_PATH=$D/stage246:$D/stage90:$D:out/regional_pilot_20261028/shim:.  # job_early246.sh's
SCORE_PATH=$D/stage246:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.  # job_s246_score.sh's
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16 PYTHONWARNINGS=ignore
mkdir -p "$O/logs" "$I/logs" "$I/exports" || finish "FAILED: cannot make $I"
[ -e "$I/score.json" ] && finish "FAILED: $I/score.json already exists"
echo "$(date '+%F %T') stage 246 interim40k on $(hostname); $(nproc) CPUs; warm.py copy $(sha256sum $D/stage246/warm.py | cut -c1-12)"
for f in "${!EARLY[@]}"; do
    [ "$(sha256sum "$O/$f" 2> /dev/null | cut -c1-12)" = "${EARLY[$f]}" ] || finish "FAILED: $f is not this morning's copy"
done
echo "the nine frozen early copies match pre/early.log"

# 1. the step-40,000 exports
export PYTHONPATH=$EXPORT_PATH
python -c "import warm, extra246, export246
for m in (warm, extra246, export246):
    assert m.__file__.endswith('/stage246/' + m.__name__ + '.py'), m.__file__
print('warm, extra246 and export246 from stage246')" || finish "FAILED: modules"
read -r ROWS SHA < <(python -c "import json
g = json.load(open('$O/extra/gates.json'))
assert g['E']['pass'] and g['P']['pass']
print(g['E']['rows'], g['E']['sha256'])") || finish "FAILED: $O/extra/gates.json lacks passing gates P and E"
TOTAL=$((MAIN_ROWS + ROWS))
EXTRA_LINE="extra bank: $ROWS rows from $O/extra/bank (sha256 $SHA); training set $MAIN_ROWS + $ROWS = $TOTAL rows, order seed 246"
GAUGE="gauge recomputed over all $TOTAL training rows ($MAIN_ROWS of the bank, $ROWS extra; the bank's split alone has $MAIN_ROWS)"
for SEED in 42 1 2; do
    RUN=${P1}_c20_50k_j3_amigo_s$SEED
    LOG=$A/logs/$RUN.log
    K=$A/runs/${RUN}_step40k
    OUT=$I/exports/${RUN}_step40k.npz
    if [ -f "$OUT" ]; then echo "s$SEED: exported already"; continue; fi
    [ -f "$A/runs/$RUN/model_$STEP.pt" ] || finish "FAILED: s$SEED has no model_$STEP.pt"
    grep -qxF "$EXTRA_LINE" "$LOG" || finish "FAILED: s$SEED's log does not name gate E's extra bank"
    rm -rf "$K" && mkdir -p "$K" || finish "FAILED: cannot make $K"
    python -c "import json, sys
r = json.load(open(sys.argv[1]))
assert r['extra_bank']['rows'] == $ROWS and r['extra_bank']['sha256'] == '$SHA', 'the report names another extra bank'
json.dump(r, open(sys.argv[2], 'w'), indent=1)" "$A/runs/$RUN/report.json" "$K/report.json" \
        || finish "FAILED: s$SEED's report.json (unreadable mid-write, or another extra bank)"
    cp "$A/runs/$RUN/model_$STEP.pt" "$K/model.pt" || finish "FAILED: cannot copy s$SEED's model_$STEP.pt"
    python -c "import torch, sys
s = torch.load(sys.argv[1], map_location='cpu')
assert int(s['step']) == $STEP, s['step']
print('checkpoint step', s['step'])" "$K/model.pt" || finish "FAILED: s$SEED's model_$STEP.pt is not step $STEP"
    python "$D/stage246/export246.py" "$I/exports" "$K" > "$I/logs/export40k_B_s$SEED.log" 2>&1
    [ -f "$OUT" ] || finish "FAILED: no step-40,000 export for s$SEED (see $I/logs/export40k_B_s$SEED.log)"
    grep -qxF "$GAUGE" "$I/logs/export40k_B_s$SEED.log" || finish "FAILED: s$SEED's export did not use all training rows"
    sha256sum "$OUT" | cut -c1-12,65- | sed "s|$O/||"
    echo "$(date '+%F %T') s$SEED exported at step 40,000"
done

# 2. the folder of links score246.py reads as its --adni root
ABS=$(pwd)
rm -rf "$ROOT" && mkdir -p "$ROOT/stage246/exports_20k" "$ROOT/stage246/exports" "$ROOT/stage246/extra_codes" \
    || finish "FAILED: cannot make $ROOT"
for st in stage220 stage131 stage233; do ln -s "$ABS/$A/$st" "$ROOT/$st" || finish "FAILED: link $st"; done
for SEED in 42 1 2; do
    RUN=${P1}_c20_50k_j3_amigo_s$SEED
    CV=${P1}_c20_20k_j3_v100_s$SEED
    ln -s "$ABS/$O/exports_20k_early/${RUN}_step20k.npz" "$ROOT/stage246/exports_20k/${RUN}_step20k.npz" \
        && ln -s "$ABS/$I/exports/${RUN}_step40k.npz" "$ROOT/stage246/exports/$RUN.npz" \
        && ln -s "$ABS/$O/extra_codes_early/${RUN}_step20k.npz" "$ROOT/stage246/extra_codes/${RUN}_step20k.npz" \
        && ln -s "$ABS/$O/extra_codes_early/$CV.npz" "$ROOT/stage246/extra_codes/$CV.npz" \
        || finish "FAILED: links for s$SEED"
done
while read -r l; do [ -e "$l" ] || finish "FAILED: broken link $l"; done < <(find "$ROOT" -type l)
echo "links: $(find "$ROOT" -type l | wc -l), none broken"

# 3. the scoring and the rules, as job_s246_score.sh runs them
export PYTHONPATH=$SCORE_PATH
python -c "import score246, core246, core240, batches, memorisation, seed_stability, recon_check
import adni_anchors, own_parts, shared_measures, code_to_code, recross, width, panel_check, sklearn
for m in (score246, core246, core240, batches, memorisation, seed_stability, recon_check):
    assert m.__file__.endswith('/stage246/' + m.__name__ + '.py'), m.__file__
for m in (adni_anchors, own_parts, shared_measures, code_to_code, recross, width):
    assert m.__file__.endswith('/stage187/' + m.__name__ + '.py'), m.__file__
assert panel_check.__file__.endswith('/stage90/panel_check.py'), panel_check.__file__
print('score246.py and its modules from stage246; the readout from stage187; panel_check from stage90')" \
    || finish "FAILED: scoring modules"
: > "$I/finals.txt"
for s in 42 1 2; do
    run=${P1}_c20_50k_j3_amigo_s$s
    if [ -f "$A/logs/$run.log" ]; then
        { grep -E '^step +(50|20000|50000) |^extra bank: ' "$A/logs/$run.log" | grep -v rebuilt || true; } \
            | cut -c1-400 | sed "s/^/$run: /" >> "$I/finals.txt"
    fi
    for run in ${P1}_c20_20k_j3_v100_s$s ${P1}_c20_20k_j3_s$s; do
        if [ -f "$A/logs/$run.log" ]; then
            { grep -E '^step +20000 ' "$A/logs/$run.log" | grep -v rebuilt || true; } | cut -c1-240 \
                | sed "s/^/$run: /" >> "$I/finals.txt"
        fi
    done
done
python "$D/stage246/score246.py" score "$I/score.json" --adni "$ROOT" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --extra "$O/extra" > "$I/logs/score.log" 2>&1
status=$?
grep -E '^(loaded|new subjects|split|anatomy|cohorts|SCORE)' "$I/logs/score.log" | cut -c1-200 || true
[ -s "$I/score.json" ] || finish "FAILED: score246.py exited with status $status and wrote no score.json"
grep -q '^SCORE' "$I/logs/score.log" || finish "FAILED: score246.py exited with status $status before the end"
python -c "import json, sys
m = json.load(open(sys.argv[1]))['missing']
assert not m, m
print('nothing missing: B50 (step 40,000) loaded for all three seeds')" "$I/score.json" \
    || finish "FAILED: score.json names missing exports"
python "$D/stage246/score246.py" rules "$I/score.json" --gates "$O/extra/gates.json" \
    --counts "$O/extra/bank_counts.json" --finals "$I/finals.txt" --summary "$I/rules.txt" > "$I/logs/rules.log" 2>&1 \
    || finish "FAILED: rules (see $I/logs/rules.log)"
for f in "$I/score.json" "$I/finals.txt" "$I/rules.txt" "$I/rules.json" "$I/logs/score.log" "$I/logs/rules.log"; do
    if grep -qE "$IDS" "$f"; then
        finish "FAILED: $f holds something shaped like a subject ID"
    fi
done
finish DONE
