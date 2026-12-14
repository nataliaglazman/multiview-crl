#!/bin/bash
# Stage 157, step 1 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 8 Dec about 09:35, before any
# result): a 1 mm ADNI bank (adni/bank_n4_192) from the cluster's adni_bank.py with stages 68 and 130's data, labels,
# split check, N4 and exclusion rule plus --spacing 1 --res 192; its normative residuals (step 3's --residual input);
# the identity check against bank_n4_96; then resolution_check.py (2 mm against 1 mm). Stage 130's job.sh, one step
# finer. The bank and its log (which names excluded subjects) stay on the cluster; only check.json and this log's
# summary lines are meant to leave it.
#   bash out/burden_feasibility_20261102/stage157/job_s157a.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage157
B3=$A/bank_n4_64
B2=$A/bank_n4_96
B1=$A/bank_n4_192
ADNI_DATA=/nfs/home/nglazman/data/ADNI_stripped_masks
ADNI_LABELS=/nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv
SPLIT=$REPO/results/encoder_adni/runs/encoder_adni_conv_mlp_s42_demog/split.json
export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}  # SimpleITK, installed for stage 68
export PYTHONUNBUFFERED=1 BANK_WORKERS=30 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$D/stage157:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
exec 9>"$O/job.lock"
flock -n 9
rm -f "$O/DONE"
echo "$(date '+%F %T') stage 157 step 1 on $(hostname)"
python -c "import SimpleITK, torch; print('SimpleITK', getattr(SimpleITK, '__version__', '?'), '| torch', torch.__version__)"
if ! grep -q "BANK DONE" "$B1.log" 2> /dev/null; then
    echo "$(date '+%F %T') the 1 mm bank"
    check=()
    if [ -f "$SPLIT" ]; then check=(--check-split "$SPLIT"); fi
    python "$D/adni_bank.py" "$B1" --data-dir "$ADNI_DATA" --labels "$ADNI_LABELS" --bias-correction n4 \
        "${check[@]}" --spacing 1 --res 192 > "$B1.log" 2>&1
fi
grep -q "BANK DONE" "$B1.log" || { echo "the 1 mm bank did not finish (see $B1.log on the cluster)"; exit 1; }
grep -E "^grid |^(train|val|test) [0-9]+$|^largest brain volume" "$B1.log" || true
if [ ! -f "$B1/basis_flair.npz" ] || [ ! -f "$B1/test_flair_res.npy" ] || ! grep -q "RESIDUAL DONE" "$B1.residual.log"; then
    echo "$(date '+%F %T') residuals"
    OMP_NUM_THREADS=16 python "$D/residual_bank.py" "$B1" t1 flair > "$B1.residual.log" 2>&1
fi
grep -q "RESIDUAL DONE" "$B1.residual.log" || { echo "the residuals did not finish"; exit 1; }
echo "$(date '+%F %T') identity check"
python - "$B2" "$B1" <<'PY'
import sys
import numpy as np
a, b = sys.argv[1:3]
for split in ("train", "val", "test"):
    x = np.load(f"{a}/{split}_ids.npy", allow_pickle=True).astype(str)
    y = np.load(f"{b}/{split}_ids.npy", allow_pickle=True).astype(str)
    if not np.array_equal(x, y):
        sys.exit(f"the 1 mm bank's {split} subjects differ from the 2 mm bank's ({len(x)} against {len(y)})")
    print(f"{split}: {len(x)} subjects in both banks, in the same order")
PY
du -sh "$B1" | cut -f1 | sed 's/^/1 mm bank size: /'
echo "$(date '+%F %T') the check"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python "$D/stage157/resolution_check.py" "$O/check.json" \
    --anchors "$A/stage105/anchors.csv" --manifest "$B3/manifest.csv" --banks "2mm=$B2" "1mm=$B1" > "$O/logs/check.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/check.json"; then echo "check.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 157 step 1 DONE"
