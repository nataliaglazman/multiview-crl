#!/bin/bash
# Stage 392: the reading job itself on made-up people, in the checkout of stage 384's rehearsal.   bash trial392r.sh CHECKOUT
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" || exit 1
D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage392 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -rf "${H:?}"; mkdir -p "$H" ../bin392; cp "$HERE"/*.py "$HERE"/*.sh "$HERE/rules_frozen.md" "$H/"
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_read392.sh")")
[ -e "$A/stage376/parts/bias_FF_side_17.npz" ] && [ -e "$A/stage392/DONE_F16_g15_s1" ] || PYTHONPATH=$P $PY "$H/world392r.py" make "$A" || exit 1
rm -rf "$A"/stage392/{local,parts,bias,fits,joined,logs,own*,*.json,rule.txt}; mkdir -p "$A/stage392/logs"
$PY - "$D" <<'END'
import re, sys, hashlib
from pathlib import Path
D = sys.argv[1]; job = Path(D) / "stage392/job_read392.sh"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D).replace("$H", D + "/stage392")); now = sha(f) if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 6").replace("--jobs 9", "--jobs 6"))
END
printf '#!/bin/bash\ncase "$1" in */read392.py | */recount392.py) exec %s %s/world392r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin392/python; chmod +x ../bin392/python
SECONDS=0; PATH=$PWD/../bin392:$PATH bash "$H/job_read392.sh"; echo "$SECONDS s"; cat "$A/stage392/rule.txt" 2> /dev/null | cut -c1-230
