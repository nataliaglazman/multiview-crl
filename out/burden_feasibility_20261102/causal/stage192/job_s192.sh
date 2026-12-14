#!/bin/bash
# Stage 192 inside one Run:ai CPU job (rules in causal/stage192/NOTES.md, written 12 Dec about 22:07, before any of its
# results): stage 177's verify.py score (amendment A1's command) and stage 181's recross.py score, both unchanged, now
# that adni/stage157/exports holds three 1 mm contrastive seeds. The code is the checkout's stage177/ and stage181/
# copies (submit_s192.sh checks them against the PC's). Only the two score.json files, the inputs' checksums and the
# logs (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage192/job_s192.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage192
SHIM=out/regional_pilot_20261028/shim
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONWARNINGS=ignore
mkdir -p "$O/v177/logs" "$O/r181/logs"
echo "$(date '+%F %T') stage 192 on $(hostname)"
(cd "$A" && sha256sum stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{42,1,2}.npz) > "$O/inputs.txt"
cat "$O/inputs.txt"
MODS="diagnosis new_labels adni_anchors added_value code_to_code name_content own_parts shared_measures adni_confounding
    biomarker_graph adni_audit nuisance both_views swap_tests leftover_tests more_labels"
check() { # STAGE MODULE...
    local stage=$1; shift
    PYTHONPATH=$D/$stage:$D/stage90:$D:$SHIM:. python -c "
import importlib, sys
for name in sys.argv[1:]:
    m = importlib.import_module(name)
    assert m.__file__.endswith('/$stage/' + name + '.py'), m.__file__
print('modules from $stage')" "$@"
}
check stage177 verify $MODS
echo "$(date '+%F %T') stage 177's scorer"
PYTHONPATH=$D/stage177:$D/stage90:$D:$SHIM:. python "$D/stage177/verify.py" score "$O/v177/score.json" \
    --tables173 "$A/stage173/tables" --tables146 "$A/stage146/tables" \
    --exports "$A/stage131/exports" --exports1 "$A/stage157/exports" --ae-dir157 "$A/stage157" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --bank3 "$A/bank_n4_64" \
    --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    > "$O/v177/logs/score.log" 2>&1
grep -E "^(label check|V1|V2|V4|SCORE)" "$O/v177/logs/score.log" | cut -c1-200 || true
check stage181 recross verify width $MODS
echo "$(date '+%F %T') stage 181's scorer"
PYTHONPATH=$D/stage181:$D/stage90:$D:$SHIM:. python "$D/stage181/recross.py" score "$O/r181/score.json" \
    --exports "$A/stage131/exports" --exports1 "$A/stage157/exports" --ae-dir157 "$A/stage157" \
    --ae64 "$A/stage120/trained.npz" --ae64s1 "$A/stage148/ae64_s1/trained.npz" \
    --ae64s2 "$A/stage148/ae64_s2/trained.npz" --ae16 "$A/stage115b_autoencoder/trained.npz" --bank3 "$A/bank_n4_64" \
    --bank2 "$A/bank_n4_96" --exports20 "$A/stage131/exports" --exports150 "$A/stage150" --ae-wide "$A/stage175" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/r181/logs/score.log" 2>&1
grep -E "^(A |B |SCORE)" "$O/r181/logs/score.log" | cut -c1-200 || true
for f in "$O/v177/score.json" "$O/r181/score.json" "$O/inputs.txt"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 192 DONE"
