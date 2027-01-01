#!/bin/bash
# The scoring job of stage 432, the script itself, on made-up people beside stage 406's made-up world (linked, not changed).   bash rehearse432.sh WORK; the first job as sent, then the part of the new job
set -uo pipefail
cd "$(dirname "$0")" || exit 1
T3=$(pwd) C=$(cd ../.. && pwd) W=$1 N=432 WORLD=${2:-matching} OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/stage{430,420,415,$N}; cp "$C/stage$N"/{read$N.py,read430.py,export$N.py,recount$N.py,warm.py,job_score$N.sh,NOTES.md} "$R/stage$N/"; cp "$C/stage420/read420.py" "$R/stage420/"; cp "$C/stage415/read415.py" "$R/stage415/"
[ -e "$W/checkout/$D/reference" ] || cp -r "$C/../reference" "$W/checkout/$D/reference"; for p in training models data eval utils; do [ -e "$W/checkout/$p" ] || ln -s "$C/../../../$p" "$W/checkout/$p"; done
cp --remove-destination "$C/stage406/read406.py" "$R/stage406/"
cp --remove-destination "$C/stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 5/' "$R/stage304/quick/bias304.py"  # 5 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage$N H=$D/stage$N J=$D/stage$N/job_score$N.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$J")")
fix() { "$PY" - "$D" "$N" <<'END'
import hashlib, sys
from pathlib import Path
D, n = Path(sys.argv[1]), sys.argv[2]; sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / f"stage{n}/job_score{n}.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / f"stage{n}")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 3").replace("--jobs 10", "--jobs 3").replace("--jobs 8", "--jobs 1") + "\n")
END
}
PYTHONPATH=$P "$PY" "$T3/world432.py" "$PWD" "$WORLD" > "$W/world.log" 2>&1 || { tail -5 "$W/world.log"; exit 1; }
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { bash "$J" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; run; echo "$SECONDS s"; cut -c1-300 $O/rule.txt; cut -c1-200 $O/bias.txt
tail -n 8 $O/logs/recount.log | cut -c1-250; head -3 $O/measures.csv
mkdir -p "$D/stage431c"; cp "$T3"/{recount432.py,job_432b.sh} "$D/stage431c/"
echo "=== the new part"; J=$D/stage431c/job_432b.sh
"$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); job = D / "stage431c/job_432b.sh"; L = job.read_text().splitlines()
for i, x in enumerate(L):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage432")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): L[i] = f"check {path} {hashlib.sha256(real.read_bytes()).hexdigest()[:12]}"
job.write_text("\n".join(L).replace("--jobs 10", "--jobs 3") + "\n")
END
SECONDS=0; bash "$J" 2>&1 | cut -c1-250; echo "$SECONDS s"; tail -n 8 $O/logs/recount.log | cut -c1-250; head -8 $O/bias.txt | cut -c1-200; ls $O/logs
"$PY" -c "
import numpy as np; d=dict(np.load('$O/draws.npz')); d['p8_w_side'][1,:]+=1e-3; np.savez('$O/draws.npz',**d)"
echo "SPOILT a reading: $(bash "$J" 2>&1 | tail -n 1)"; echo TRIAL DONE
