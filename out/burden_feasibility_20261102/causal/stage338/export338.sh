#!/bin/bash
# Stage 338: exports one checkpoint's codes with stage 276's export276.py, if they are not there yet. On a GPU at the end of
# job_train338.sh, or on the CPU at the start of the scoring job.   bash export338.sh RUN STEP     (from the repository's folder)
set -euo pipefail
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage338
RUN=$1 STEP=$2 NAME=$1_step$2
export PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:.
good() {
    python - "$O/exports/$NAME.npz" "$STEP" <<'PY'
import json, sys
import numpy as np
d = np.load(sys.argv[1])
assert json.loads(str(d["meta"]))["step"] == int(sys.argv[2]), "the export records another step"
assert d["code_train"].shape[-1] == 512 and np.isfinite(d["code_train"]).all(), d["code_train"].shape
PY
}
if [ -e "$O/exports/$NAME.npz" ] && good 2> /dev/null; then exit 0; fi
mkdir -p "$O/ckpt/$NAME" "$O/exports" "$O/logs"
cp "$A/runs/$RUN/report.json" "$O/ckpt/$NAME/report.json"
ln -sfn "$PWD/$A/runs/$RUN/model_$(printf %05d "$STEP").pt" "$O/ckpt/$NAME/model.pt"
rm -f "$O/exports/$NAME.npz"  # only this run's own export, half-written if a restart cut it
python "$D/stage276/export276.py" "$O/exports" "$O/ckpt/$NAME" >> "$O/logs/export_$NAME.log" 2>&1
good
echo "$(date '+%F %T') exported $NAME"
