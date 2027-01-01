#!/bin/bash
# Stage 415's CPU job script itself, start to end, on made-up people, beside stage 406's made-up world (linked, not changed).   bash trial415.sh WORK
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R/stage415"; cp "$S"/{read415.py,job_score415.sh,NOTES.md,world415.py} "$R/stage415/"
cp --remove-destination "$S/../stage406/read406.py" "$R/stage406/"
cp --remove-destination "$S/../stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 20/' "$R/stage304/quick/bias304.py"  # 20 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage415; mkdir -p $O
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(H=$D/stage415 A=$A; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage415/job_score415.sh")")
PYTHONPATH=$P "$PY" "$D/stage415/world415.py" "$PWD" || exit 1
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage415/job_score415.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith(("check $", "check eval")):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage415")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 5").replace("--jobs 10", "--jobs 5") + "\n")
END
}
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
again() { bash "$D/stage415/job_score415.sh" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; bash "$D/stage415/job_score415.sh" > "$W/job.log" 2>&1; echo "job: $SECONDS s: $(tail -n 1 "$W/job.log")"; head -3 $O/rule.txt; cat $O/bias.txt
"$PY" "$S/recount415.py" $O/draws.npz $O/result.json; echo "recount exit $?"
mkdir "$W/good"; cp $O/{result,bias,gate}.json $O/{rule,bias}.txt "$W/good/"
"$PY" -c "
import json; d=json.load(open('$O/result.json')); d['gaps']['step 20,000; side; many small matches minus one match']['253, families alike'][1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount415.py" $O/draws.npz "$W/bad.json" | tail -n 1
spoil() { cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ -z "${4:-}" ] && fix; rm -f $5; echo "$3: $(again)"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
E=$A/stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz
spoil $E "d['code_val']=d['code_val']+1" "SPOILT an autoencoder code, checksum" keep ""
spoil $E "d['ids_val'][[0,1]]=d['ids_val'][[1,0]]" "SPOILT order of people in it" "" ""
spoil $E "d['code_val'][0,3,3]=np.nan" "SPOILT not finite" "" ""
spoil $A/stage406/parts/code_c42.npz "d['unread'][0,3]+=.0002" "SPOILT stage 406's reading by .0002" "" $O/parts/c42.npz
spoil $A/stage406/bias_run/bias/code_c42_0_side.npz "d['bias'][0,3]+=.0006" "SPOILT stage 406's bias by .0006" "" ""
rm $O/DONE_s1; echo "SPOILT one training missing: $(again)"; touch $O/DONE_s1
rm -r $O/parts $O/bias_run/bias; for s in 42 1 2; do for t in 20000 $([ $s = 42 ] && echo 14000; [ $s = 1 ] && echo 12000; [ $s = 2 ] && echo 06000); do f=c512_20k_j1p5_aeenc_scanonly_s${s}_step$t.npz; "$PY" -c "
import numpy as np, json; a='$A/stage415/exports/adni_n4_96_codebatch_predict0_small256w4_$f'; m=str(np.load(a)['meta']); d=dict(np.load('$A/stage333/exports/adni_n4_96_codebatch_predict0_$f')); d['meta']=m; np.savez(a,**d)"; done; done
echo "NO GAIN: $(again)"; tail -n 1 $O/logs/result.log; "$PY" "$S/recount415.py" $O/draws.npz $O/result.json | tail -1
echo x >> "$D/stage415/NOTES.md"; echo "SPOILT rules: $(again)"
