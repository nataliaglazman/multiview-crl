#!/bin/bash
# Stage 260: the C half of check_layers260.sh with the cluster's root warm.py (69506dc92387; the PC's is 24d2c6355401,
# which only adds options c512 does not use), for training, export and layers260.py alike. CPU, stand-in bank only.
#   bash out/burden_feasibility_20261102/causal/stage260/check_layers260_cw.sh
set -euo pipefail
W=/tmp/claude-9972/-home-ng24-projects-multiview-crl/e6cb032b-cd0c-42c1-85d8-f3a45cbc4f48/scratchpad
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
S=$D/causal/stage260
PY=$HOME/miniconda3/envs/monai_env/bin/python
E251=$W/s251/exporttest
T=$W/s260/layertest_cw
OUT=$S/check_layers260_cw.txt
SHIM=$REPO/out/regional_pilot_20261028/shim
rm -rf "$T"
mkdir -p "$T/bank" "$T/stage90" "$T/cw" "$T/runs" "$T/exports" "$T/layers" "$T/logs"
cp "$E251/stage90/adni_width.py" "$T/stage90/adni_width.py"
cp "$W/s260/clustercode/warm_root.py" "$T/cw/warm.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
[ "$(sha256sum "$T/cw/warm.py" | cut -c1-12)" = 69506dc92387 ] || { echo "not the cluster's root warm.py"; exit 1; }
ln -s "$D/reference" "$T/cw/reference"  # warm.py reads reference/flags.txt beside itself
for f in "$E251"/bank/*.npy; do ln -s "$(readlink -f "$f")" "$T/bank/$(basename "$f")"; done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
echo "layers260.py $(sha256sum "$S/layers260.py" | cut -c1-12); warm (cluster root) 69506dc92387; adni_width (cluster) 04369a9e05ec" > "$OUT"
CRUN=adni_n4_96_codebatch_predict1_c512_20k_j3_s42
RECIPE=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0
    --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 512)
P=$T/cw:$T/stage90:$D:$SHIM:$REPO
PYTHONPATH=$P "$PY" "$T/cw/warm.py" "$T/bank" "$T/runs/$CRUN" cold 4 4 "${RECIPE[@]}" --seed 42 --device cpu \
    > "$T/logs/$CRUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$T/logs/$CRUN.log" || { echo "$CRUN did not finish training"; tail "$T/logs/$CRUN.log"; exit 1; }
PYTHONPATH=$P "$PY" -c "import warm; assert warm.__file__ == '$T/cw/warm.py', warm.__file__"
PYTHONPATH=$P "$PY" "$T/stage90/adni_width.py" export "$T/exports" "$T/runs/$CRUN" > "$T/logs/export_C.log" 2>&1
test -f "$T/exports/$CRUN.npz" || { echo "missing C export"; cat "$T/logs/export_C.log"; exit 1; }
PYTHONPATH=$S:$P "$PY" "$S/layers260.py" C "$T/runs/$CRUN" "$T/exports/$CRUN.npz" "$T/layers" 42 --grid 4 \
    > "$T/logs/layers_C.log" 2>&1 || { cat "$T/logs/layers_C.log"; exit 1; }
grep -E '^(GATE E|C|LAYERS DONE)' "$T/logs/layers_C.log" | cut -c1-200 | tee -a "$OUT"
"$PY" - "$T/layers" >> "$OUT" <<'PYEOF'
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
ok = True
for name, width in {"Cmap100": 64, "Cpool100": 64, "Chidden100": 64, "Ccode100": 64, "Cfull": 512}.items():
    with np.load(d / f"{name}_s42.npz") as z:
        good = all(z[f"code_{s}"].shape == (2, n, width) and np.isfinite(z[f"code_{s}"]).all()
                   for s, n in (("train", 64), ("val", 32), ("test", 32)))
    ok &= good
    print(f"{name}: {'ok' if good else 'WRONG'}")
info = json.loads((d / "C_s42.json").read_text())
ok &= info["gate_e"]["passes"]
print("C gate E", "passes" if info["gate_e"]["passes"] else "FAILS", "min corr",
      min(r["min_corr"] for r in info["gate_e"]["views"]), "max rms/sd", max(r["max_rms_over_sd"] for r in info["gate_e"]["views"]))
print("CHECK LAYERS (CLUSTER WARM) PASSES" if ok else "CHECK LAYERS (CLUSTER WARM) FAILS")
PYEOF
tail -n 1 "$OUT"
