#!/bin/bash
# Stage 222: run job_train.sh's export steps end to end on a stand-in bank, for both arms: train 4 steps (checkpoints at
# 2 and 4, --keep-checkpoints), export the run with export222.py, then build the mid-run folder as the job does
# (report.json + model_00002.pt as model.pt) and export that too. adni_width.py is the cluster's copy, first on the path.
set -euo pipefail
S=/tmp/claude-9972/-home-ng24-projects-multiview-crl/21539cb7-b464-48da-9a38-8a2b0763bc9c/scratchpad/s222
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$S/exporttest
rm -rf "$T"; mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_10k"
cp "$S/adni_width_cluster.py" "$T/stage90/adni_width.py"
for f in "$S"/smoke/bank/*.npy; do ln -s "$f" "$T/bank/$(basename "$f")"; done
for key in t1_04 flair t1_04_res flair_res; do ln -s "$S/smoke/bank/val_$key.npy" "$T/bank/test_$key.npy"; done
"$PY" - "$T/bank" <<'EOF'
import sys
import numpy as np
bank = sys.argv[1]
for split in ("train", "val", "test"):
    n = np.load(f"{bank}/{split}_t1_04.npy", mmap_mode="r").shape[0]
    np.save(f"{bank}/{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))
    print(split, n)
EOF
export PYTHONPATH=$D/causal/stage222:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
COMMON=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
    --predict-weight 0 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints --device cpu)
for ARM in A E; do
    case "$ARM" in A) EXTRA=(--recon-only); TAG=recononly ;; E) EXTRA=(--backbone ae); TAG=aeenc ;; esac
    RUN=adni_n4_96_codebatch_predict0_c20_20k_j3_${TAG}_s42
    "$PY" "$D/causal/stage222/warm.py" "$T/bank" "$T/runs/$RUN" cold 4 2 "${COMMON[@]}" "${EXTRA[@]}" --seed 42 \
        > "$T/$RUN.log" 2>&1
    grep -qE '^(TEST|DONE)' "$T/$RUN.log" || { echo "$RUN did not finish training"; exit 1; }
    ls "$T/runs/$RUN"
    "$PY" -c "import warm; assert warm.__file__.endswith('/stage222/warm.py'), warm.__file__; print('export imports', warm.__file__)"
    "$PY" "$D/causal/stage222/export222.py" "$T/exports" "$T/runs/$RUN" > "$T/export_$ARM.log" 2>&1
    test -f "$T/exports/$RUN.npz" || { echo "missing export: $T/exports/$RUN.npz"; cat "$T/export_$ARM.log"; exit 1; }
    K=$T/runs/${RUN}_step10k
    mkdir -p "$K"
    cp "$T/runs/$RUN/report.json" "$K/report.json"
    cp "$T/runs/$RUN/model_00002.pt" "$K/model.pt"
    "$PY" "$D/causal/stage222/export222.py" "$T/exports_10k" "$K" > "$T/export10k_$ARM.log" 2>&1
    test -f "$T/exports_10k/${RUN}_step10k.npz" || { echo "missing export: ${RUN}_step10k.npz"; cat "$T/export10k_$ARM.log"; exit 1; }
    grep -h -E "^(backbone|EXPORT)" "$T/export_$ARM.log" "$T/export10k_$ARM.log" | cut -c1-200
    "$PY" - "$T/exports/$RUN.npz" "$T/exports_10k/${RUN}_step10k.npz" <<'EOF'
import json, sys
import numpy as np
final, mid = (np.load(p) for p in sys.argv[1:])
for name, z in (("final", final), ("mid", mid)):
    meta = json.loads(str(z["meta"]))
    shapes = {k: z[k].shape for k in z.files if k.startswith("code")}
    finite = all(np.isfinite(z[k]).all() for k in z.files if k.startswith("code"))
    print(name, "step", meta["step"], "run", meta["run"], shapes, "finite", finite)
gap = max(float(np.abs(final[k] - mid[k]).max()) for k in final.files if k.startswith("code"))
print("final and mid-run codes differ by", gap)
assert json.loads(str(final["meta"]))["step"] == 4 and json.loads(str(mid["meta"]))["step"] == 2 and gap > 0
EOF
done
echo "EXPORT PATH PASSES"
