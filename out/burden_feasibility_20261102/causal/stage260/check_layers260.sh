#!/bin/bash
# Stage 260: layers260.py end to end on stage 251's stand-in bank (64^3, 64/32/32 subjects; no ADNI data), on the CPU.
#   C: a c512-like run (stage 150's recipe at 512 units, 4 steps) trained with the root's warm.py, exported with the
#      cluster's adni_width.py (04369a9e05ec) as stage 150 exports, then layers260.py C (--grid 4: the stand-in's 16^3
#      map averaged to E's 4^3 grid).
#   E: stage 251's export check run (E512's flags, 50 steps) and its export, then layers260.py E.
# Checks gate E passes for both, the outputs' shapes, and that a second call refuses. Writes check_layers260.txt.
#   bash out/burden_feasibility_20261102/causal/stage260/check_layers260.sh
set -euo pipefail
W=/tmp/claude-9972/-home-ng24-projects-multiview-crl/e6cb032b-cd0c-42c1-85d8-f3a45cbc4f48/scratchpad
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
S=$D/causal/stage260
PY=$HOME/miniconda3/envs/monai_env/bin/python
E251=$W/s251/exporttest
T=$W/s260/layertest
OUT=$S/check_layers260.txt
SHIM=$REPO/out/regional_pilot_20261028/shim
rm -rf "$T"
mkdir -p "$T/bank" "$T/stage90" "$T/runs" "$T/exports" "$T/layers" "$T/logs"
cp "$E251/stage90/adni_width.py" "$T/stage90/adni_width.py"
[ "$(sha256sum "$T/stage90/adni_width.py" | cut -c1-12)" = 04369a9e05ec ] || { echo "not the cluster's adni_width.py"; exit 1; }
for f in "$E251"/bank/*.npy; do ln -s "$(readlink -f "$f")" "$T/bank/$(basename "$f")"; done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
{
    echo "layers260.py $(sha256sum "$S/layers260.py" | cut -c1-12)"
    echo "warm (root) $(sha256sum "$D/warm.py" | cut -c1-12) warm (stage228) $(sha256sum "$D/causal/stage228/warm.py" | cut -c1-12) export228 $(sha256sum "$D/causal/stage228/export228.py" | cut -c1-12) adni_width (cluster) 04369a9e05ec"
} > "$OUT"
CRUN=adni_n4_96_codebatch_predict1_c512_20k_j3_s42
ERUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s42
RECIPE=(--pool tail --t1key t1_04 --real --residual --jitter 3 --rotate 3 --patch-weight 0
    --contrastive-loss-type infonce --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units 512)
ROOT_PATH=$T/stage90:$D:$SHIM:$REPO
PYTHONPATH=$ROOT_PATH "$PY" "$D/warm.py" "$T/bank" "$T/runs/$CRUN" cold 4 4 "${RECIPE[@]}" --seed 42 --device cpu \
    > "$T/logs/$CRUN.log" 2>&1
grep -qE '^(TEST|DONE)' "$T/logs/$CRUN.log" || { echo "$CRUN did not finish training"; tail "$T/logs/$CRUN.log"; exit 1; }
PYTHONPATH=$ROOT_PATH "$PY" "$T/stage90/adni_width.py" export "$T/exports" "$T/runs/$CRUN" > "$T/logs/export_C.log" 2>&1
test -f "$T/exports/$CRUN.npz" || { echo "missing C export"; cat "$T/logs/export_C.log"; exit 1; }
echo "C: trained 4 steps with the root's warm.py and exported" | tee -a "$OUT"
PYTHONPATH=$S:$ROOT_PATH "$PY" "$S/layers260.py" C "$T/runs/$CRUN" "$T/exports/$CRUN.npz" "$T/layers" 42 --grid 4 \
    > "$T/logs/layers_C.log" 2>&1 || { cat "$T/logs/layers_C.log"; exit 1; }
PYTHONPATH=$S:$D/causal/stage228:$T/stage90:$D:$SHIM:$REPO "$PY" "$S/layers260.py" E "$E251/runs/$ERUN" \
    "$E251/exports/$ERUN.npz" "$T/layers" 42 > "$T/logs/layers_E.log" 2>&1 || { cat "$T/logs/layers_E.log"; exit 1; }
grep -E '^(GATE E|C|E)' "$T/logs/layers_C.log" "$T/logs/layers_E.log" | cut -c1-300 | sed "s|$T/logs/||" | tee -a "$OUT"
if PYTHONPATH=$S:$ROOT_PATH "$PY" "$S/layers260.py" C "$T/runs/$CRUN" "$T/exports/$CRUN.npz" "$T/layers" 42 --grid 4 \
    > "$T/logs/layers_C_again.log" 2>&1; then echo "a second call did not refuse"; exit 1; fi
grep -q "refused" "$T/logs/layers_C_again.log" || { echo "a second call failed without refusing"; exit 1; }
echo "a second call refuses" | tee -a "$OUT"
"$PY" - "$T/layers" >> "$OUT" <<'EOF'
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
sizes = {"train": 64, "val": 32, "test": 32}
expect = {"Cmap100": 4 * 4 * 4 * 64, "Cpool100": 448, "Chidden100": 100, "Ccode100": 512, "Cfull": 512,
          "Emap100": 4 * 4 * 4 * 64, "Ecode100": 512, "Efull": 512}
ok = True
for name, width in expect.items():
    with np.load(d / f"{name}_s42.npz") as z:
        cols = width if name.endswith("full") else min(100, 64, width)
        for s, n in sizes.items():
            shape = z[f"code_{s}"].shape
            good = shape == (2, n, cols) and np.isfinite(z[f"code_{s}"]).all() and len(z[f"ids_{s}"]) == n
            ok &= good
        print(f"{name}: {z['code_train'].shape} {z['code_val'].shape} {z['code_test'].shape} {'ok' if good else 'WRONG'}")
for kind in ("C", "E"):
    info = json.loads((d / f"{kind}_s42.json").read_text())
    print(kind, "gate E", "passes" if info["gate_e"]["passes"] else "FAILS",
          {k: round(v[0]["min_corr"], 8) if False else None for k, v in {}.items()},
          "min corr", min(r["min_corr"] for r in info["gate_e"]["views"]),
          "max rms/sd", max(r["max_rms_over_sd"] for r in info["gate_e"]["views"]), "widths", info["widths"])
    ok &= info["gate_e"]["passes"]
print("CHECK LAYERS PASSES" if ok else "CHECK LAYERS FAILS")
EOF
tail -n 1 "$OUT"
