#!/bin/bash
# Stage 262: export262.py on stage 251's stand-in (64^3 bank, its E512 check run and export; no ADNI data), on the CPU.
# The stand-in bank's own training split stands in for the extra bank, so code_extra must equal code_train exactly.
#   bash out/burden_feasibility_20261102/causal/stage262/check_export262.sh
set -euo pipefail
W=/tmp/claude-9972/-home-ng24-projects-multiview-crl/e6cb032b-cd0c-42c1-85d8-f3a45cbc4f48/scratchpad
REPO=/home/ng24/projects/multiview-crl
D=$REPO/out/burden_feasibility_20261102
S=$D/causal/stage262
PY=$HOME/miniconda3/envs/monai_env/bin/python
E251=$W/s251/exporttest
T=$W/s262/exporttest
OUT=$S/check_export262.txt
SHIM=$REPO/out/regional_pilot_20261028/shim
ERUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s42
rm -rf "$T"
mkdir -p "$T"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
P=$S:$D/causal/stage228:$E251/stage90:$D:$SHIM:$REPO
echo "export262.py $(sha256sum "$S/export262.py" | cut -c1-12); warm (stage228) $(sha256sum "$D/causal/stage228/warm.py" | cut -c1-12); export228 $(sha256sum "$D/causal/stage228/export228.py" | cut -c1-12)" > "$OUT"
BANK=$(PYTHONPATH=$P "$PY" -c "import json; print(json.load(open('$E251/runs/$ERUN/report.json'))['args']['bank'])")
PYTHONPATH=$P "$PY" "$S/export262.py" "$T/E512_s42.npz" "$E251/runs/$ERUN" "$E251/exports/$ERUN.npz" "$BANK" \
    > "$T/export.log" 2>&1 || { cat "$T/export.log"; exit 1; }
grep -E '^(GATE X|EXPORT DONE)' "$T/export.log" | tee -a "$OUT"
if PYTHONPATH=$P "$PY" "$S/export262.py" "$T/E512_s42.npz" "$E251/runs/$ERUN" "$E251/exports/$ERUN.npz" "$BANK" \
    > "$T/again.log" 2>&1; then echo "a second call did not refuse"; exit 1; fi
grep -q refused "$T/again.log" && echo "a second call refuses" | tee -a "$OUT"
"$PY" - "$T/E512_s42.npz" "$E251/exports/$ERUN.npz" >> "$OUT" <<'PYEOF'
import json
import sys

import numpy as np

with np.load(sys.argv[1]) as z, np.load(sys.argv[2]) as e:
    same_extra = np.array_equal(z["code_extra"], z["code_train"])
    shapes = {k: z[k].shape for k in ("code_train", "code_val", "code_test", "code_extra")}
    diff = max(float(np.abs(z[f"code_{s}"] - e[f"code_{s}"]).max()) for s in ("train", "val", "test"))
info = json.loads(open(sys.argv[1].replace(".npz", ".json")).read())
print("shapes", shapes)
print("code_extra equals code_train:", same_extra)
print(f"largest difference from the stand-in export: {diff:.3g}; gate X passes: {info['gate_x']['passes']}")
print("CHECK EXPORT PASSES" if same_extra and info["gate_x"]["passes"] else "CHECK EXPORT FAILS")
PYEOF
tail -n 1 "$OUT"
