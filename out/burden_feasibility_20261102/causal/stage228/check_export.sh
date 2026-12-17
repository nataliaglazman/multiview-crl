#!/bin/bash
# Stage 228: run job_train.sh's export steps end to end on a stand-in bank, for all three arms: train 4 steps (checkpoints
# at 2 and 4, --keep-checkpoints), export the run with export228.py, build the mid-run folder as the job does
# (report.json + model_00002.pt as model.pt) and export that, then pick the best held-out checkpoint with the job's own
# snippet (cut from job_train.sh, so it is the code that runs) and export it. adni_width.py is the cluster's copy, first
# on the path. Stage 222's check_export.sh, adapted.
set -euo pipefail
S=/tmp/claude-9972/-home-ng24-projects-multiview-crl/af482f27-64c9-43c4-a9bd-0e31d1cdc534/scratchpad/s228
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
PY=$HOME/miniconda3/envs/monai_env/bin/python
T=$S/exporttest
rm -rf "$T"; mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/exports_10k" "$T/exports_best"
cp "$S/adni_width_cluster.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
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
export PYTHONPATH=$D/causal/stage228:$T/stage90:$D:$REPO/out/regional_pilot_20261028/shim:$REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
# the job's best-checkpoint snippet, cut from job_train.sh between its BEST=$( and the closing )
sed -n '/^BEST=\$(python/,/^)$/p' "$D/causal/stage228/job_train.sh" | sed '1s/.*/python3 - "$1" <<'"'"'EOF'"'"'/;$d' > "$T/best.sh"
grep -q 'heldout_recon' "$T/best.sh" || { echo "could not cut the best-checkpoint snippet"; exit 1; }
for ARM in P PJ PQ; do
    case "$ARM" in
        P) PIPE=(--residual --jitter 3 --rotate 3); TAG=j3_aerecon ;;
        PJ) PIPE=(--residual --jitter 0 --rotate 0); TAG=j0_aerecon ;;
        PQ) PIPE=(--jitter 3 --rotate 3); TAG=j3_nores_aerecon ;;
    esac
    COMMON=(--pool tail --t1key t1_04 --real "${PIPE[@]}" --patch-weight 0 --contrastive-loss-type infonce
        --predict-weight 0 --content-units 20 --code-batches 500 --code-neighbours 31 --keep-checkpoints
        --backbone ae --recon-only --device cpu)
    RUN=adni_n4_96_codebatch_predict0_c20_20k_${TAG}_s42
    "$PY" "$D/causal/stage228/warm.py" "$T/bank" "$T/runs/$RUN" cold 4 2 "${COMMON[@]}" --seed 42 > "$T/$RUN.log" 2>&1
    grep -qE '^(TEST|DONE)' "$T/$RUN.log" || { echo "$RUN did not finish training"; tail "$T/$RUN.log"; exit 1; }
    ls "$T/runs/$RUN"
    "$PY" -c "import warm; assert warm.__file__.endswith('/stage228/warm.py'), warm.__file__; print('export imports', warm.__file__)"
    "$PY" "$D/causal/stage228/export228.py" "$T/exports" "$T/runs/$RUN" > "$T/export_$ARM.log" 2>&1
    test -f "$T/exports/$RUN.npz" || { echo "missing export: $T/exports/$RUN.npz"; cat "$T/export_$ARM.log"; exit 1; }
    K=$T/runs/${RUN}_step10k
    mkdir -p "$K"
    cp "$T/runs/$RUN/report.json" "$K/report.json"
    cp "$T/runs/$RUN/model_00002.pt" "$K/model.pt"
    "$PY" "$D/causal/stage228/export228.py" "$T/exports_10k" "$K" > "$T/export10k_$ARM.log" 2>&1
    test -f "$T/exports_10k/${RUN}_step10k.npz" || { echo "missing export: ${RUN}_step10k.npz"; cat "$T/export10k_$ARM.log"; exit 1; }
    # the best held-out checkpoint: the job's snippet reads steps >= 2000, so here the report's steps are scaled by 1000
    "$PY" - "$T/runs/$RUN/report.json" "$T/scaled_$ARM.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
for row in r["history"]:
    row["step"] *= 1000
json.dump(r, open(sys.argv[2], "w"))
print("held-out reconstruction by step", [(row["step"], round(row["heldout_recon"], 6)) for row in r["history"]])
EOF
    BEST=$(bash "$T/best.sh" "$T/scaled_$ARM.json")
    STEP=$((BEST / 1000))
    echo "best held-out checkpoint at (scaled) step $BEST, the run's step $STEP"
    B=$T/runs/${RUN}_best
    mkdir -p "$B"
    cp "$T/runs/$RUN/report.json" "$B/report.json"
    if [ "$STEP" = 4 ]; then cp "$T/runs/$RUN/model.pt" "$B/model.pt"; else cp "$T/runs/$RUN/model_$(printf %05d "$STEP").pt" "$B/model.pt"; fi
    "$PY" "$D/causal/stage228/export228.py" "$T/exports_best" "$B" > "$T/exportbest_$ARM.log" 2>&1
    test -f "$T/exports_best/${RUN}_best.npz" || { echo "missing export: ${RUN}_best.npz"; cat "$T/exportbest_$ARM.log"; exit 1; }
    grep -h -E "^(backbone|EXPORT)" "$T/export_$ARM.log" "$T/export10k_$ARM.log" "$T/exportbest_$ARM.log" | cut -c1-200
    "$PY" - "$T/exports/$RUN.npz" "$T/exports_10k/${RUN}_step10k.npz" "$T/exports_best/${RUN}_best.npz" "$STEP" <<'EOF'
import json, sys
import numpy as np
final, mid, best = (np.load(p) for p in sys.argv[1:4])
for name, z in (("final", final), ("mid", mid), ("best", best)):
    meta = json.loads(str(z["meta"]))
    shapes = {k: z[k].shape for k in z.files if k.startswith("code")}
    finite = all(np.isfinite(z[k]).all() for k in z.files if k.startswith("code"))
    assert finite and all(v[-1] == 20 for v in shapes.values()), (name, shapes)
    print(name, "step", meta["step"], "run", meta["run"], shapes, "finite", finite)
gap = max(float(np.abs(final[k] - mid[k]).max()) for k in final.files if k.startswith("code"))
print("final and mid-run codes differ by", gap)
assert json.loads(str(final["meta"]))["step"] == 4 and json.loads(str(mid["meta"]))["step"] == 2 and gap > 0
assert json.loads(str(best["meta"]))["step"] == int(sys.argv[4])
EOF
done
echo "EXPORT PATH PASSES"
