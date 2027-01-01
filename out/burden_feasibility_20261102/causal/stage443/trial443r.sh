#!/bin/bash
# The scoring job script itself on made-up people beside stage 406's made-up world (linked, not changed). After stage 428's trial428r.sh.   bash trial443r.sh WORK true|false
set -uo pipefail
cd "$(dirname "$0")" || exit 1
C=$(cd .. && pwd) W=$1 KIND=$2 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/stage{443,420,415}; cp "$C"/stage443/{read443.py,job_score443.sh,NOTES.md} "$R/stage443/"; cp "$C/stage420/read420.py" "$R/stage420/"; cp "$C/stage415/read415.py" "$R/stage415/"
cp --remove-destination "$C/stage406/read406.py" "$R/stage406/"
cp --remove-destination "$C/stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 5/' "$R/stage304/quick/bias304.py"  # 5 studies a measure
sed -i 's/^LINE, KEEP, START, PATTERNS = .015, 1e-4, .002, 512$/LINE, KEEP, START, PATTERNS = .015, 1e-4, .002, 128/' "$R/stage443/read443.py"; grep -c 'PATTERNS = .*128' "$R/stage443/read443.py"  # about 250 made-up training people: 512 patterns do not exist
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage443 H=$D/stage443 J=$D/stage443/job_score443.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$J")")
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage443/job_score443.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage443")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py", "read443.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 4").replace("--jobs 10", "--jobs 4") + "\n")
END
}
PYTHONPATH=$P "$PY" "$C/stage443/world443.py" "$PWD" "$KIND" > "$W/world.log" 2>&1 || { tail -5 "$W/world.log"; exit 1; }
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { bash "$J" 12 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; run; echo "$SECONDS s"; cut -c1-260 $O/rule.txt; cut -c1-160 $O/bias.txt | tail -n 26; head -n 3 $O/measures.csv | cut -c1-300
again() { "$PY" "$C/stage443/recount443.py" $O/draws.npz "$1" 12; }
again $O/result.json; echo "recount exit $?"
"$PY" -c "
import json; d=json.load(open('$O/result.json')); k=next(iter(d['gaps'])); d['gaps'][k]['253, families alike'][1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
again "$W/bad.json" | tail -n 1
[ "$KIND" = true ] || exit 0
spoil() { cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ "${4:-}" = keep ] || fix; echo "$3: $(run)"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
E=$(ls $O/exports/*c1024*_s1_step20000.npz | head -n 1) V=$(ls $O/saved/*c64*aerecon*_s1_step20000.npz)
spoil $E "d['ids_val'][[0,1]]=d['ids_val'][[1,0]]" "SPOILT order of people in a new code"
spoil $V "d['code_test'][0,0,0]=np.nan" "SPOILT a value that is not a number, saved code"
spoil $E "d['code_train'][1,5,7]=np.nan" "SPOILT a value that is not a number, new code"
spoil $A/stage421/parts/n1.npz "d['side'][0,3]+=.0002" "SPOILT stage 421's reading by .0002"
spoil $A/stage421/parts/n1.npz "d['side'][0,3]+=1" "SPOILT stage 421's reading, checksum" keep
F=$A/runs/adni_n4_192_codebatch_predict0_c1024_20k_j3_aeenc5_scanonly_s1/report.json; cp $F "$W/keep.json"; "$PY" -c "
import json; d=json.load(open('$F')); d['history'][0]['heldout']['heldout_loss']+=.003; json.dump(d,open('$F','w'))"; echo "SPOILT start of a run: $(run)"; cp "$W/keep.json" $F
rm $O/parts/n1024x2.npz; "$PY" -c "
import numpy as np; np.savez('$O/parts/n1024x2.npz', **{h: np.full((1001, 265), np.nan) for h in ('side', 'T1', 'FLAIR')})"; echo "SPOILT a reading that is not a number: $(run)"; rm $O/parts/n1024x2.npz
for x in small_c64_s2 first; do mv $O/DONE_$x "$W/"; echo "SPOILT $x missing: $(run)"; mv "$W/DONE_$x" $O/; done
echo x >> "$H/NOTES.md"; echo "SPOILT rules: $(run)"
