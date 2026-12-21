#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage282
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
export PYTHONPATH=$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage90:$D:$D/stage274:$D/stage282:out/regional_pilot_20261028/shim:.
python -c 'import score274, seeds260, memorisation, seed_stability, score251, retrain, width, adni_anchors, own_parts, shared_measures, code_to_code
for m, folder in [(score274,"stage274"), (seeds260,"stage260"), (memorisation,"stage222"), (seed_stability,"stage222"), (score251,"stage251")] + [(m, "stage187") for m in (retrain,width,adni_anchors,own_parts,shared_measures,code_to_code)]:
    assert m.__file__.endswith("/"+folder+"/"+m.__name__+".py"), m.__file__'
python -m score282 score "$O/score.json" --adni "$A" --bank2 "$A/bank_n4_96" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
python -m score282 rules "$O/score.json" --summary "$O/rules.txt" > "$O/logs/rules.log" 2>&1
for file in "$O/score.json" "$O/rules.txt"; do
    test -s "$file" && ! grep -aEq '[0-9]{3}_S_[0-9]{3,5}' "$file"
done
echo "stage 282 scoring DONE"
