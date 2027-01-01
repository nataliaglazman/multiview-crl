#!/bin/bash
# Stage 420's two jobs without a graphics card, the scripts themselves, on made-up people beside stage 406's made-up world (linked, not changed).   bash trial420.sh WORK
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R"/{stage420,stage415}; cp "$S"/{read420.py,job_first420.sh,job_final420.sh,NOTES.md,world420.py} "$R/stage420/"; cp "$S/../stage415/read415.py" "$R/stage415/"
cp --remove-destination "$S/../stage406/read406.py" "$R/stage406/"
cp --remove-destination "$S/../stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 20/' "$R/stage304/quick/bias304.py"  # 20 studies a measure
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage420
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(H=$D/stage420 A=$A; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage420/job_final420.sh")")
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
for job in (D / "stage420/job_first420.sh", D / "stage420/job_final420.sh"):
    lines = job.read_text().splitlines()
    for i, x in enumerate(lines):
        if x.startswith(("check $", "check eval")):
            _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage420")))
            if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
            else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
    job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 4").replace("--jobs 10", "--jobs 4") + "\n")
END
}
PYTHONPATH=$P "$PY" "$D/stage420/world420.py" "$PWD" > "$W/world.log" 2>&1 || { tail -3 "$W/world.log"; exit 1; }
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
run() { bash "$D/stage420/job_$1420.sh" 2>&1 | tail -n 1 | cut -c1-300; }
SECONDS=0; run first; echo "$SECONDS s"; cat $O/first.txt
SECONDS=0; run final; echo "$SECONDS s"; cut -c1-420 $O/rule.txt; cat $O/bias.txt
"$PY" "$S/recount420.py" $O/draws.npz $O/result.json; echo "recount exit $?"
"$PY" "$S/recount420.py" $O/first_draws.npz $O/first.json; echo "recount exit $?"
"$PY" -c "
import json; d=json.load(open('$O/result.json')); v=d['answers']['1, the pairing: 415 minus own-scan answers']['lead']; v[1]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount420.py" $O/draws.npz "$W/bad.json" | tail -n 1
spoil() { cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ "${4:-}" = keep ] || fix; [ -n "${5:-}" ] && rm -f "$O/parts/$5"; echo "$3: $(run "${6:-final}")"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
E=$O/exports/adni_n4_96_codebatch_predict0_own256share_c512_20k_j1p5_aerecon_scanonly_s1_step20000.npz
spoil $E "d['ids_val'][[0,1]]=d['ids_val'][[1,0]]" "SPOILT order of people in a new code"
spoil $E "d['code_val'][0,3,3]=np.nan" "SPOILT not finite"
spoil $O/style/a1.npz "d['moved'][0,3:400,3]=np.nan" "SPOILT changed scans' codes" "" style_a1.npz
spoil $A/stage415/parts/me42.npz "d['side'][0,3]+=.0002" "SPOILT stage 415's reading by .0002" "" m42.npz first
spoil $A/stage415/bias_run/bias/me42_0_side.npz "d['bias'][0,3]+=.0006" "SPOILT stage 415's bias by .0006"
spoil $A/stage384/local/gram_Sf.npz "d['all_0']=d['all_0']+1" "SPOILT neutral features, checksum" keep
mv $O/logs/style.log $W/; echo "SPOILT no changed scans: $(run final)"; mv $W/style.log $O/logs/
echo x >> "$D/stage420/NOTES.md"; echo "SPOILT rules: $(run final)"
