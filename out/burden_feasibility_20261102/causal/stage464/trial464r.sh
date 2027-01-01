#!/bin/bash
# The ADNI scoring job script itself on made-up people beside stage 406's made-up world (linked, not changed). After stage 443's trial443r.sh.   bash trial464r.sh WORK ahead|same|behind
set -uo pipefail
cd "$(dirname "$0")" || exit 1
C=$(cd .. && pwd) W=$1 KIND=$2 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/stage{464,420,415}; cp "$C"/stage464/{read464.py,job_adni464.sh,NOTES.md} "$R/stage464/"; cp "$C/stage420/read420.py" "$R/stage420/"; cp "$C/stage415/read415.py" "$R/stage415/"
cp --remove-destination "$C/stage406/read406.py" "$R/stage406/"
cp --remove-destination "$C/stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 5/' "$R/stage304/quick/bias304.py"  # 5 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage464/adni_read H=$D/stage464 J=$D/stage464/job_adni464.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$J")")
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage464/job_adni464.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage464")))
        if "/adni/" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 3").replace("--jobs 10", "--jobs 3") + "\n")
END
}
mkdir -p "$A/stage464"
PYTHONPATH=$P "$PY" "$C/stage464/world464r.py" "$PWD" "$KIND" > "$W/world.log" 2>&1 || { tail -5 "$W/world.log"; exit 1; }
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { bash "$J" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; run; echo "$SECONDS s"; cut -c1-260 $O/rule.txt; cut -c1-160 $O/bias.txt | tail -n 26
"$PY" "$C/stage464/recount464.py" $O/draws.npz $O/result.json; echo "recount exit $?"
"$PY" -c "
import json; d=json.load(open('$O/result.json')); k=next(iter(d['gaps'])); d['gaps'][k]['253, families alike'][1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$C/stage464/recount464.py" $O/draws.npz "$W/bad.json"
[ "$KIND" = ahead ] || exit 0
spoil() { cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ "${4:-}" = keep ] || fix; echo "$3: $(run)"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
E=$(ls $A/stage464/exports/*_s1_step20000.npz)
spoil $E "d['ids_val'][[0,1]]=d['ids_val'][[1,0]]" "SPOILT order of people in a new code"
spoil $E "d['code_train'][1,5,7]=np.nan" "SPOILT a value that is not a number, new code"
spoil $A/stage427/parts/b1.npz "d['side'][0,3]+=.0002" "SPOILT stage 427's reading by .0002"
spoil $A/stage427/parts/b1.npz "d['side'][0,3]+=1" "SPOILT stage 427's reading, checksum" keep
spoil $A/stage427/bias_run/bias/b42_0_side.npz "d['bias'][0,3]+=1e-3" "SPOILT stage 427's bias by .001"
mv $A/stage464/DONE_s2 "$W/"; echo "SPOILT a training that is not done: $(run)"; mv "$W/DONE_s2" $A/stage464/
echo x >> "$H/NOTES.md"; echo "SPOILT rules: $(run)"
echo TRIAL DONE
