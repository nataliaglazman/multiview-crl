#!/bin/bash
# Stage 421's job without a graphics card, the scripts themselves, on made-up people beside stage 406's made-up world (linked, not changed).   bash trial421.sh WORK
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/{stage421,stage415}; cp "$S"/{read421.py,job_score421.sh,NOTES.md,world421.py} "$R/stage421/"; mkdir "$R/stage420"; cp "$S/../stage420/read420.py" "$R/stage420/"; cp "$S/../stage415/read415.py" "$R/stage415/"
cp --remove-destination "$S/../stage406/read406.py" "$R/stage406/"
cp --remove-destination "$S/../stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 20/' "$R/stage304/quick/bias304.py"  # 20 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage421
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(H=$D/stage421 A=$A; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage421/job_score421.sh")")
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for job in (D / "stage421/job_score421.sh",):
    lines = job.read_text().splitlines()
    for i, x in enumerate(lines):
        if x.startswith(("check $", "check eval")):
            _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage421")))
            if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
            else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
    job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 4").replace("--jobs 10", "--jobs 4") + "\n")
END
}
PYTHONPATH=$P "$PY" "$D/stage421/world421.py" "$PWD" > "$W/world.log" 2>&1 || { tail -3 "$W/world.log"; exit 1; }
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { bash "$D/stage421/job_score421.sh" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; run; echo "$SECONDS s"; cut -c1-420 $O/rule.txt; cat $O/bias.txt
"$PY" "$S/recount421.py" $O/draws.npz $O/result.json; echo "recount exit $?"
"$PY" -c "
import json; d=json.load(open('$O/result.json')); d['gaps']['side; many small matches minus one match, 1 mm']['253, families alike'][1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount421.py" $O/draws.npz "$W/bad.json" | tail -n 1
spoil() { cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ "${4:-}" = keep ] || fix; echo "$3: $(run)"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
E=$O/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s1_step20000.npz
spoil $E "d['ids_val'][[0,1]]=d['ids_val'][[1,0]]" "SPOILT order of people in a new code"
spoil $A/stage406/parts/code_ae1.npz "d['unread'][0,3]+=.0002" "SPOILT stage 406's reading by .0002"
spoil $A/stage406/bias_run/bias/code_c42_0_side.npz "d['bias'][0,3]+=.0006" "SPOILT stage 406's bias by .0006"
spoil $A/stage406/ce1.npz "d['code']=d['code']+1" "SPOILT a partner's code, checksum" keep
rm $O/DONE_s1; echo "SPOILT one training missing: $(run)"
echo x >> "$D/stage421/NOTES.md"; echo "SPOILT rules: $(run)"
