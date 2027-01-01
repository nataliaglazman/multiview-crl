#!/bin/bash
# Stage 355: the whole check, and the pilot's scans, on made-up people.   bash trial355.sh WORK > trial355.log
set -e; echo 600 > /proc/self/oom_score_adj
cd "$(dirname "$0")"; export PYTHONPATH=.:../stage343:../stage340:../stage330:../..:../../../.. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4; PY=~/miniconda3/envs/monai_env/bin/python
one() { OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$@"; }
$PY spots355.py test
M=$1  # REST=1 in front: goes on from the second program, on a folder where the parts before it are done
if [ "${REST:-0}" = 0 ]; then
[ ! -e "$M" ]; mkdir -p "$M"
one $PY mock355.py "$M"
echo '{"t1": [0, 0.22, 0], "flair": [0, 0.89, 0]}' > "$M/small.json"
one $PY spots355.py place "$M/place.json" --adni "$M" --small "$M/small.json" --procs 4 
one $PY spots355.py draw "$M/draw" --adni "$M" --place "$M/place.json" --procs 4
$PY spots355.py read "$M/read.json" --adni "$M" --place "$M/place.json" --draw "$M/draw"
fi
one $PY recount355.py "$M/place.json" "$M/read.json" "$M/draw" --adni "$M" --procs 4 | tee "$M/recount.log"
grep -qx "RECOUNT AGREES" "$M/recount.log"
$PY spots355.py bank "$M/bank_k4" --adni "$M" --place "$M/place.json" --draw "$M/draw" --spots 4 --reads "$M/read.json"
$PY spots355.py bank "$M/bank_k4x4" --adni "$M" --place "$M/place.json" --draw "$M/draw" --spots 4 --times 4
# a wrong draw is refused: another person's scaling, and another place
$PY - "$M" <<'P'
import json, sys, shutil, subprocess, os
from pathlib import Path
import numpy as np
m = Path(sys.argv[1]); shutil.copytree(m / "draw", m / "bad")
d = dict(np.load(m / "bad/draw_t1.npz")); d["a"] = d["a"][::-1] * 1.5; np.savez(m / "bad/draw_t1.npz", **d)
run = lambda *x: subprocess.run([sys.executable, *map(str, x)], capture_output=True, text=True)
c = run("spots355.py", "bank", m / "wrong", "--adni", m, "--place", m / "place.json", "--draw", m / "bad", "--spots", 32, "--reads", m / "read.json")
print("scaling of others:", (c.stdout + c.stderr).strip().splitlines()[-1][:160])
p = json.loads((m / "place.json").read_text()); p["voxels"][0][0] += 1; (m / "moved.json").write_text(json.dumps(p))
c = run("recount355.py", m / "moved.json", m / "read.json", m / "draw", "--adni", m, "--procs", 4)
print("a place moved by 1 mm:", (c.stdout + c.stderr).strip().splitlines()[-1][:160])
P
echo TRIAL DONE
