#!/bin/bash
# Stage 416: the reading job itself on made-up people with a built-in answer (world416r.py), in a copy of the checkout of stage 384's rehearsal; then with arms that fail G2 or G3.   bash trial416r.sh CHECKOUT
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" || exit 1
D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage416 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -rf "${H:?}" "$D/stage222"; mkdir -p "$H" "$D/stage222" ../bin416; cp "$HERE"/{read416.py,curve416.py,world416r.py,job_read416.sh,RULES.md} "$H/"; cp "$HERE"/../stage222/{memorisation,seed_stability}.py "$D/stage222/"
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_read416.sh")")
$PY - "$D" <<'END'
import re, sys, hashlib
from pathlib import Path
D = sys.argv[1]; job = Path(D) / "stage416/job_read416.sh"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D).replace("$H", D + "/stage416")); now = sha(f) if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 5").replace("--jobs 8", "--jobs 4"))
END
printf '#!/bin/bash\ncase "$1" in */read416.py) exec %s %s/world416r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin416/python; chmod +x ../bin416/python
read_it() { SECONDS=0; PATH=$PWD/../bin416:$PATH bash "$H/job_read416.sh" | sed 's/^20[0-9-]* [0-9:]* //' | cut -c1-700; echo "$SECONDS s"; }
again() { rm -rf "$A"/stage416/{joined,local,parts,*.json,rule.txt}; }  # the reading alone from the start
for world in better level; do
    echo "== WORLD $world"; rm -rf "${A:?}/stage416"; PYTHONPATH=$P $PY "$H/world416r.py" make "$A" $world || exit 1
    read_it; if [ $world = better ]; then cut -c1-260 "$A/stage416/rule.txt"; else grep -v '^  \(region\|R2\|[LXP][0-9]\|  \)' "$A/stage416/rule.txt" | grep -v "one scan\|; [a-z]* *[a-z]*, k" | cut -c1-240; tail -n 1 "$A/stage416/rule.txt"; fi
done
echo "== G3 provoked: one export of L holds other people"
f=$(ls "$A"/stage416/exports/*g09_from20k*step20000.npz); cp "$f" ../keep.npz
$PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['ids_val'] = d['ids_val'][::-1]; np.savez(sys.argv[1], **d)" "$f"; again; read_it; grep "^[LXP]: \|^  [1-4]\|not read\|PILOT" "$A/stage416/rule.txt" | cut -c1-260; cp ../keep.npz "$f"
echo "== G2 provoked: a run of X lost its DONE, and an export of L is missing: nothing can be read"
sed -i '/^DONE/d' "$A"/stage416/logs/*g05_imix*.log; mv "$f" ../keep.npz; again; read_it; ls "$A/stage416/rule.txt" 2>&1 | tail -n 1
echo "TRIAL 416 END"
