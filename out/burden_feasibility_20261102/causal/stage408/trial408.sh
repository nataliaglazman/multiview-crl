#!/bin/bash
# Stage 408's job script itself, start to end, on made-up people, beside stage 406's made-up world (linked, not changed).   bash trial408.sh WORK
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage406_trial/read/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R/stage408"; cp "$S"/{bias408.py,job_bias408.sh,rules_frozen.md} "$R/stage408/"
cp --remove-destination "$S/../stage406/read406.py" "$R/stage406/"
cp --remove-destination "$S/../stage304/quick/bias304.py" "$R/stage304/quick/"; sed -i -E 's/^K = [0-9]+/K = 20/' "$R/stage304/quick/bias304.py"; grep -n "^K = " "$R/stage304/quick/bias304.py"  # 20 studies a measure, in every worker
cd "$W/checkout" || exit 1
A=$D/adni O=$D/adni/stage408
fix() { "$PY" - "$D" <<'END'
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest()[:12]
job = D / "stage408/job_bias408.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage408")))
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py"): lines[i] = f"check {path} {sha(real.read_bytes())}"
        else: assert sha(real.read_bytes()) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6") + "\n")
END
}
fix || exit 1
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
again() { bash "$D/stage408/job_bias408.sh" 2>&1 | tail -n 1 | cut -c1-420; }
SECONDS=0; bash "$D/stage408/job_bias408.sh" > "$W/bias.log" 2>&1; echo "bias: $SECONDS s: $(tail -n 1 "$W/bias.log")"
"$PY" "$S/recount408.py" $O/bias_draws.npz $O/bias.json; echo "recount exit $?"; cp $O/bias.txt "$W/"
"$PY" -c "
import json; d=json.load(open('$O/bias.json')); d['questions']['2a regions: contrastive against untrained, 8 mm; gentler']['less by'][2]+=1e-6; json.dump(d,open('$W/bad.json','w'))"
"$PY" "$S/recount408.py" $O/bias_draws.npz "$W/bad.json" | tail -n 1
spoil() { # FILE CHANGE WHAT
    cp "$1" "$W/keep.npz"; rm "$1"; "$PY" -c "
import numpy as np; d=dict(np.load('$W/keep.npz')); $2; np.savez('$1',**d)"; [ -z "${4:-}" ] && fix; echo "$3: $(again)"; rm "$1"; cp "$W/keep.npz" "$1"; fix; }
spoil $A/stage384/bias/Rc_1_side.npz "d['bias'][0,7]+=.0006" "SPOILT stage 384's bias over all people by .0006"
spoil $A/stage384/bias/Rc_1_side.npz "d['bias'][9,7]+=.0006" "only in a resample (must pass)"
spoil $A/stage406/bias_run/bias/p8_c3_0_side.npz "d['bias'][0]+=1e-6" "SPOILT a stage 406 piece"
spoil $A/stage384/local/gram_Sf.npz "d['all_0'][0,0,0]+=1" "SPOILT saved products, checksum" keep
cp $A/stage400/ids.npy "$W/ids.npy"; rm $A/stage400/ids.npy; "$PY" -c "
import numpy as np; x=np.load('$W/ids.npy'); x[[0,1]]=x[[1,0]]; np.save('$A/stage400/ids.npy',x)"; fix; echo "SPOILT order of people: $(again)"
rm $A/stage400/ids.npy; cp "$W/ids.npy" $A/stage400/ids.npy; fix
echo x >> "$D/stage408/rules_frozen.md"; echo "SPOILT rules: $(again)"
