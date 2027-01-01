#!/bin/bash
# Stage 400: the CPU job script itself, start to end, on made-up people, beside stage 384's made-up world (linked, not changed).   bash trial400r.sh WORK
# Changed on copies: 300 people of whom 80 are new (already so in that world), checksums of made-up files, number of processes.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
S=$PWD W=$1 OLD=/data/natalia/stage384_trial/r2/checkout D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
mkdir -p "$W/bin"; cp -rs "$OLD" "$W/checkout" || exit 1
R=$W/checkout/$D; mkdir -p "$R/stage400"; cp "$S"/{read400.py,world400r.py,job_read400.sh,rules_frozen.md} "$R/stage400/"
cp --remove-destination "$S"/../stage304/quick/*.py "$R/stage304/quick/"  # that world's copy had been changed for a later test
cd "$W/checkout" || exit 1
export A=$D/adni H=$D/stage400 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage400/job_read400.sh")")
PYTHONPATH=$P "$PY" "$D/stage400/world400r.py" make "$PWD" || exit 1
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
job = D / "stage400/job_read400.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage400")))
        if "/adni" in str(real) or real.name == "all371.py": lines[i] = f"check {path} {sha(real)}"
        else: assert sha(real) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines).replace("--jobs 14", "--jobs 6").replace("--jobs 10", "--jobs 4") + "\n")
END
printf '#!/bin/bash\ncase "$1" in */read400.py) exec %s %s/stage400/world400r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
SECONDS=0; bash "$D/stage400/job_read400.sh" > "$W/read.log" 2>&1; echo "read: $SECONDS s: $(tail -n 1 "$W/read.log")"
O=$D/adni/stage400
"$PY" "$S/recount400.py" $O/draws.npz $O/result.json; echo "recount exit $?"
again() { bash "$D/stage400/job_read400.sh" 2>&1 | tail -n 1 | cut -c1-260; }  # kept pieces are used, so a second run is quick
swap() { cp --remove-destination "$1" "$1.keep"; mv "$1.keep" "$W/keep"; }
back() { rm -f "$1"; cp "$W/keep" "$1"; }
"$PY" - "$O" <<'END'
import json, sys, numpy as np
from pathlib import Path
O = Path(sys.argv[1]); w = O.parent / "stage384/result.json"; d = json.loads(w.read_text()); d["codes"]["Uf; both scans"]["copies"][0] += .0021; w.unlink(); w.write_text(json.dumps(d))
END
sed -i "s/^\(check \$A\/stage384\/result.json\) .*/\1 $(sha256sum $A/stage384/result.json | cut -c1-12)/" "$D/stage400/job_read400.sh"
echo "SPOILT reference by .0021: $(again)"
rm "$A/stage384/result.json"; ln -s "$OLD/$A/stage384/result.json" "$A/stage384/result.json"
sed -i "s/^\(check \$A\/stage384\/result.json\) .*/\1 $(sha256sum $A/stage384/result.json | cut -c1-12)/" "$D/stage400/job_read400.sh"
"$PY" -c "
import numpy as np; f='$O/ids.npy'; x=np.load(f); np.save('$W/ids', x); x[[0,1]]=x[[1,0]]; np.save(f,x)"
echo "SPOILT order of people: $(again)"; cp "$W/ids.npy" $O/ids.npy
cp $O/avg/c0_g03.npz "$W/keep"; "$PY" -c "
import numpy as np; f='$O/avg/c0_g03.npz'; d=dict(np.load(f)); d['p4'][0,:,2,3]=np.nan; np.savez(f,**d)"
rm -f $O/local/gram_p4c0.npz; echo "SPOILT a number that is not finite: $(again)"; cp "$W/keep" $O/avg/c0_g03.npz
echo "x" >> "$D/stage400/rules_frozen.md"; echo "SPOILT rules: $(again)"
