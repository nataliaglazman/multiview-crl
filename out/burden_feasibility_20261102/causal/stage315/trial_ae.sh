#!/bin/bash
# Trial of job_ae.sh on made-up scans, CPU: a small copy of the cluster's folder layout, a 32^3 stand-in bank, P1's flags at
# UNITS units, 6 steps with a checkpoint every 2. Checks: it finishes; an interrupted run continues to the same weights; the
# exports are at the run's own stop and at its twin's; the width. Usage: trial_ae.sh WORK ADNI_WIDTH_CLUSTER UNITS
set -euo pipefail
W=$1; WIDTHPY=$2; UNITS=$3
ROOT=/home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
C=$ROOT/$D/causal
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PATH=$HOME/miniconda3/envs/monai_env/bin:$PATH CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
layout() { # DIR
    mkdir -p "$1/$D/stage90" "$1/$D/stage276" "$1/$D/stage313" "$1/$D/stage315" "$1/$D/adni/stage313/stops" "$1/$D/adni/bank_n4_192" "$1/out"
    for f in "$ROOT"/*; do n=$(basename "$f"); [ "$n" = out ] || ln -sfn "$f" "$1/$n"; done
    ln -sfn "$ROOT/out/regional_pilot_20261028" "$1/out/regional_pilot_20261028"
    for f in "$ROOT/$D"/*.py "$ROOT/$D/reference"; do ln -sfn "$f" "$1/$D/$(basename "$f")"; done
    cp "$C/stage276/warm.py" "$C/stage276/export276.py" "$1/$D/stage276/"
    cp "$WIDTHPY" "$1/$D/stage90/adni_width.py"
    cp "$C"/stage313/warm.py "$C"/stage313/stop313.py "$1/$D/stage313/"
    cp "$C"/stage315/*.sh "$1/$D/stage315/"
    echo 2 > "$1/$D/adni/stage313/stops/R${UNITS}_s42.txt"
}
bank() { # DIR
$PY - "$C" "$1/$D/adni/bank_n4_192" <<'P'
import sys, glob
from pathlib import Path
import numpy as np
out = Path(sys.argv[2])
source = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/bank_causal_nofield_fixedpos")
for split, src, a, b in (("train", "train", 0, 64), ("val", "val", 0, 32), ("test", "val", 0, 32)):
    for key, name in (("t1_04", "t1"), ("flair", "flair")):
        np.save(out / f"{split}_{name}.npy", np.asarray(np.load(source / f"{src}_{key}.npy", mmap_mode="r")[a:b, ..., ::2, ::2, ::2]))
    np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(b - a)]))
print("stand-in bank", np.load(out / "train_t1.npy", mmap_mode="r").shape)
P
}
rm -rf "$W"; mkdir -p "$W"
export S315_EVERY=2 S315_CELLS=1 S315_NAP=1 S315_DEVICE=cpu
for d in whole part; do layout "$W/$d"; bank "$W/$d"; done
RUN=adni_n4_192_codebatch_predict0_c${UNITS}_20k_j3_aerecon5_scanonly_s42
sed -i 's/--code-batches 500/--code-batches 2/' "$W"/*/$D/stage315/job_ae.sh   # so that a resume at step 4 is allowed
( cd "$W/whole" && S315_LAST=6 bash $D/stage315/job_ae.sh $UNITS 42 ) &
( cd "$W/part" && S315_LAST=4 bash $D/stage315/job_ae.sh $UNITS 42 > first.log 2>&1
  rm -f $D/adni/stage315/DONE_* ; sed -i '/^DONE/d' $D/adni/logs/$RUN.log
  S315_LAST=6 bash $D/stage315/job_ae.sh $UNITS 42 ) &
wait
grep -h -E "resum" "$W"/part/$D/adni/logs/$RUN.log
$PY - "$W" "$D" "$RUN" <<'P'
import sys, json, torch, numpy as np
from pathlib import Path
w, d, run = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
a, b = (torch.load(w / x / d / "adni/runs" / run / "model_00006.pt", map_location="cpu")["model"] for x in ("whole", "part"))
print("interrupted run equals the whole run:", all(torch.equal(a[k], b[k]) for k in a), "| code width", a["encoder.net.11.weight"].shape)
for x in ("whole", "part"):
    e = sorted((w / x / d / "adni/stage315/exports").glob("*step*.npz"))
    print(x, [p.name[-12:] for p in e], np.load(e[-1])["code_val"].shape, "stops", [(p.name, p.read_text().strip()) for p in (w / x / d / "adni/stage315/stops").iterdir()])
h = json.load(open(w / "whole" / d / "adni/runs" / run / "report.json"))["history"]
print("held-out losses", [(r["step"], round(r["heldout_recon"], 4)) for r in h])
P
echo "TRIAL FINISHED"
