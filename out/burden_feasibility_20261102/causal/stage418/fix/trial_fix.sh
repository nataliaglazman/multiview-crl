#!/bin/bash
# The corrected jobs in the made-up world of trial418k.sh and trial418l.sh. First stage 415's made-up bias is spoilt the way the real one is (T1 alone); then the old check must fail and the corrected one pass.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) W=$1 D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
cd "$W/checkout" || exit 1; export PATH=$W/bin:$PATH S409_TRAIN=250 S409_PROCS=4
for x in kf lf; do rm -rf "$D/stage418$x"; cp -r "$S/$x" "$D/stage418$x"; done
"$PY" - "$D" <<'END2' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for x in ("kf", "lf"):
    job = D / f"stage418{x}/job418{x}.sh"; lines = job.read_text().splitlines()
    for i, l in enumerate(lines):
        if l.startswith("check $") or l.startswith("check eval"):
            _, path, old = l.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
            if not real.exists(): lines[i] = ""; continue
            if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
            else: assert sha(real.read_bytes()) == old, path
    job.write_text("\n".join(lines) + "\n")
END2
for x in kf lf; do (cd "$D/stage418$x" && sha256sum *.md *.py groups419.json job*.sh > frozen_fix.sha256); done
O=$D/adni/stage418k; echo "== against a both-scans reference: must fail"; bash "$D/stage418kf/job418kf.sh" | cut -c1-300
for s in 42 1 2; do cp "$O/bias/w${s}_0_T1.npz" "$D/adni/stage415/bias_run/bias/me${s}_0_side.npz"; done
sed -i "s|^check \$A/stage415/bias_run.*||" "$D"/stage418?f/job*.sh; for x in kf lf; do (cd "$D/stage418$x" && sha256sum *.md *.py groups419.json job*.sh > frozen_fix.sha256); done
echo "== against a T1-alone reference: must pass"; for x in kf lf; do bash "$D/stage418$x/job418$x.sh" | cut -c1-300; done
