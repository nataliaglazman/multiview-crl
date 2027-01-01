#!/bin/bash
# The job of stage 437, the script itself, on made-up people (stage 406's made-up world is linked, not changed).   bash trial437.sh WORK [ahead|none|unsure]
set -uo pipefail
cd "$(dirname "$0")" || exit 1
C=$(cd .. && pwd) W=$1 WORLD=${2:-ahead} OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/stage{437,432,420,415}
cp "$C"/stage437/{read437.py,export437.py,recount437.py,job_437.sh,NOTES.md} "$R/stage437/"
cp "$C"/stage432/{read432.py,read430.py,export432.py,warm.py} "$R/stage432/"; cp "$C/stage420/read420.py" "$R/stage420/"; cp "$C/stage415/read415.py" "$R/stage415/"
[ -e "$R/reference" ] || cp -r "$C/../reference" "$R/reference"; for p in training models data eval utils; do [ -e "$W/checkout/$p" ] || ln -s "$C/../../../$p" "$W/checkout/$p"; done
cp --remove-destination "$C/stage406/read406.py" "$R/stage406/"
cp --remove-destination "$C/stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 5/' "$R/stage304/quick/bias304.py"  # 5 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage437 H=$D/stage437 J=$D/stage437/job_437.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$J")")
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage437/job_437.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage437")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py", "read437.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 10", "--jobs 4").replace('"$A" 10 >', '"$A" 4 >') + "\n")
END
}
PYTHONPATH=$P:$C/stage437 "$PY" "$C/stage437/world437.py" "$PWD" "$WORLD" > "$W/world.log" 2>&1 || { tail -5 "$W/world.log"; exit 1; }
tail -n 1 "$W/world.log"; fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { WAIT=2 bash "$J" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; bash "$J" 2>&1 | cut -c1-260; echo "$SECONDS s"; head -45 $O/rule.txt | cut -c1-260; head -28 $O/bias.txt | cut -c1-200
cat $O/logs/recount.log | cut -c1-250; head -3 $O/measures.csv
[ "$WORLD" = ahead ] || { echo TRIAL DONE; exit 0; }
"$PY" -c "
import numpy as np; d=dict(np.load('$O/draws.npz')); d['code_t_side'][1,:]+=1e-3; np.savez('$O/draws.npz',**d)"
echo "SPOILT a reading: $(PYTHONPATH=$P "$PY" $H/recount437.py $O $A 4 | tail -n 1)"
spoil() { cp "$1" "$W/keep"; rm "$1"; "$PY" -c "
import numpy as np; f='$W/keep'; d=np.load(f); npy=isinstance(d,np.ndarray); d=d if npy else dict(d); $2; o=open('$1','wb'); np.save(o,d) if npy else np.savez(o,**d); o.close()"; [ "${4:-}" = keep ] || fix; echo "$3: $(run)"; rm "$1"; cp "$W/keep" "$1"; fix; }
spoil $A/stage432/parts/p8_t1.npz "d['side'][0,3]+=.0002" "SPOILT stage 432's reading by .0002"
spoil $A/stage432/parts/p8_t1.npz "d['side'][0,3]+=1" "SPOILT stage 432's reading, checksum" keep
spoil $A/stage404/parts/all_T_1_T1.npy "d[0,3]+=.0002" "SPOILT stage 404's reading by .0002"
spoil $A/stage404/bias/T_2_side.npz "d['bias'][0,3]+=.001" "SPOILT stage 404's bias by .001"
keep=$(sed -n 's/^KNOWN = //p' $H/read437.py); sed -i -E 's/^KNOWN = .*/KNOWN = {"p8_s": 0.5}/' $H/read437.py; fix; echo "SPOILT known mean: $(run)"; sed -i "s/^KNOWN = .*/KNOWN = $keep/" $H/read437.py; fix
f=$O/x42.npz; cp $f "$W/x.npz"; cp $O/n42.npz $f; rm $O/parts/*_x42.npz; echo "SPOILT people not exchanged: $(run)"; cp "$W/x.npz" $f; rm $O/parts/*_x42.npz
mv $A/stage432/bias_run/bias/p8_u2_0_side.npz "$W/b"; sed -i "s/sleep 30/sleep 1/" $J; echo "SPOILT stage 432's bias missing: $(run)"; mv "$W/b" $A/stage432/bias_run/bias/p8_u2_0_side.npz
cp $O/n1.npz "$W/n1"; mv $O/parts "$W/parts"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/n1')); d['p8'][0,:,5]=np.nan; np.savez('$O/n1.npz',**d)"
echo "SPOILT not a number: $(run)"; rm -r $O/parts; mv "$W/parts" $O/parts; cp "$W/n1" $O/n1.npz
echo x >> "$H/NOTES.md"; echo "SPOILT rules: $(run)"
echo TRIAL DONE
