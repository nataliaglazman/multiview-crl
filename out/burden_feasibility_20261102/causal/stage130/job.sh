#!/bin/bash
# Stage 130, step 1 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 16:12, before any
# result): a 2 mm ADNI bank (adni/bank_n4_96) from the cluster's adni_bank.py with stage 68's data, labels, split check,
# N4 and exclusion rule plus --spacing 2 --res 96; its normative residuals; the identity check against bank_n4_64; then
# resolution_check.py. The bank and its log (which names excluded subjects) stay on the cluster; only check.json and
# this log's summary lines are meant to leave it.
#   bash out/burden_feasibility_20261102/stage130/job.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
REPO=$(pwd)
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage130
B3=$A/bank_n4_64
B2=$A/bank_n4_96
ADNI_DATA=/nfs/home/nglazman/data/ADNI_stripped_masks
ADNI_LABELS=/nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv
SPLIT=$REPO/results/encoder_adni/runs/encoder_adni_conv_mlp_s42_demog/split.json
export PYTHONUSERBASE=${PYTHONUSERBASE:-/nfs/home/nglazman/.pyuser/py312}  # SimpleITK, installed for stage 68
export PYTHONUNBUFFERED=1 BANK_WORKERS=30 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$D/stage130:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
exec 9>"$O/job.lock"
flock -n 9
rm -f "$O/DONE"
echo "$(date '+%F %T') stage 130 step 1 on $(hostname)"
python -c "import SimpleITK, torch; print('SimpleITK', getattr(SimpleITK, '__version__', '?'), '| torch', torch.__version__)"
if ! grep -q "BANK DONE" "$B2.log" 2> /dev/null; then
    echo "$(date '+%F %T') the 2 mm bank"
    check=()
    if [ -f "$SPLIT" ]; then check=(--check-split "$SPLIT"); fi
    python "$D/adni_bank.py" "$B2" --data-dir "$ADNI_DATA" --labels "$ADNI_LABELS" --bias-correction n4 \
        "${check[@]}" --spacing 2 --res 96 > "$B2.log" 2>&1
fi
grep -q "BANK DONE" "$B2.log" || { echo "the 2 mm bank did not finish (see $B2.log on the cluster)"; exit 1; }
grep -E "^grid |^(train|val|test) [0-9]+$|^largest brain volume" "$B2.log" || true
if [ ! -f "$B2/basis_flair.npz" ] || [ ! -f "$B2/test_flair_res.npy" ]; then
    echo "$(date '+%F %T') residuals"
    OMP_NUM_THREADS=16 python "$D/residual_bank.py" "$B2" t1 flair > "$B2.residual.log" 2>&1
fi
echo "$(date '+%F %T') identity check"
python - "$B3" "$B2" <<'EOF'
import sys
import numpy as np
a, b = sys.argv[1:3]
for split in ("train", "val", "test"):
    x = np.load(f"{a}/{split}_ids.npy", allow_pickle=True).astype(str)
    y = np.load(f"{b}/{split}_ids.npy", allow_pickle=True).astype(str)
    if not np.array_equal(x, y):
        sys.exit(f"the 2 mm bank's {split} subjects differ from the 3 mm bank's ({len(x)} against {len(y)})")
    print(f"{split}: {len(x)} subjects in both banks, in the same order")
EOF
echo "$(date '+%F %T') the check"
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python "$D/stage130/resolution_check.py" "$O/check.json" \
    --anchors "$A/stage105/anchors.csv" --manifest "$B3/manifest.csv" --banks "3mm=$B3" "2mm=$B2" > "$O/logs/check.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/check.json"; then echo "check.json holds a subject ID"; exit 1; fi
echo DONE > "$O/DONE"
echo "$(date '+%F %T') stage 130 step 1 DONE"
