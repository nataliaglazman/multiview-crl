#!/bin/bash
# Stage 403: the reading job itself on made-up people, in a copy of the checkout of stage 384's rehearsal (the join is rehearsed by mock403.sh, on made-up scans).   bash trial403r.sh CHECKOUT
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" || exit 1
D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage403 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -rf "${H:?}" "${A:?}/stage403"; mkdir -p "$H" "$D/stage352" ../bin403; cp "$HERE"/{read403.py,world403r.py,job_read403.sh,RULES.md} "$H/"; cp "$HERE/../stage352/curve352.py" "$D/stage352/"
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_read403.sh")")
PYTHONPATH=$P $PY "$H/world403r.py" make "$A" || exit 1
mkdir -p "$A/stage403/logs" "$A/stage403/curves"; echo '{}' > "$A/stage403/curves/none.json"
$PY - "$D" <<'END'
import re, sys, hashlib
from pathlib import Path
D = sys.argv[1]; job = Path(D) / "stage403/job_read403.sh"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D).replace("$H", D + "/stage403")); now = sha(f) if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 15", "--jobs 6").replace("--jobs 12", "--jobs 6"))
END
printf '#!/bin/bash\ncase "$1" in */read403.py) exec %s %s/world403r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin403/python; chmod +x ../bin403/python
SECONDS=0; PATH=$PWD/../bin403:$PATH bash "$H/job_read403.sh"; echo "$SECONDS s"; cut -c1-260 "$A/stage403/rule.txt" 2> /dev/null | head -60
