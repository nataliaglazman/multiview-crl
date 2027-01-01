#!/bin/bash
# Stage 426: the reading job itself on made-up people with a built-in answer (world426r.py), in a copy of the checkout of stage 416's rehearsal; then with arms that fail G2 or G3 and a bias that rests on other
# readings. From stage 416's trial416r.sh. 20 studies a measure in place of 100.   bash trial426r.sh CHECKOUT
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$1" || exit 1
echo 600 > /proc/self/oom_score_adj
D=out/burden_feasibility_20261102; export A=$D/adni H=$D/stage426 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
rm -rf "${H:?}"; mkdir -p "$H" ../bin426; cp "$HERE"/{read426.py,curve426.py,world426r.py,job_read426.sh,RULES.md,groups419.json} "$H/"
(cd "$H" && sha256sum RULES.md read426.py curve426.py groups419.json > files.sha256)
sed -i 's/^K = 100 /K = 20 /' "$D/stage304/quick/bias304.py"
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$H/job_read426.sh")")
rehearse() { # the job's checksums become those of the rehearsal's files
    $PY - "$D" <<'END'
import re, sys, hashlib
from pathlib import Path
D = sys.argv[1]; job = Path(D) / "stage426/job_read426.sh"; sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D)); now = sha(f) if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f.name)
    return f"check {m[1]} {now}"
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 3").replace("--jobs 8", "--jobs 3").replace("--jobs 5", "--jobs 3"))
END
}
printf '#!/bin/bash\ncase "$1" in */read426.py) exec %s %s/world426r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > ../bin426/python; chmod +x ../bin426/python
read_it() { SECONDS=0; PATH=$PWD/../bin426:$PATH bash "$H/job_read426.sh" | sed 's/^20[0-9-]* [0-9:]* //' | cut -c1-700; echo "$SECONDS s"; }
again() { rm -rf "$A"/stage426/{joined,local,parts,bias,*.json,rule.txt}; }  # the reading alone from the start
for world in better level; do
    echo "== WORLD $world"; rm -rf "${A:?}/stage426"; PYTHONPATH=$P $PY "$H/world426r.py" make "$A" $world || exit 1
    rehearse; read_it; if [ $world = better ]; then cut -c1-260 "$A/stage426/rule.txt"; else sed -n 1,8p "$A/stage426/rule.txt"; tail -n 1 "$A/stage426/rule.txt"; fi
done
echo "== the bias rests on other readings: the job must fail"
$PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['unread'][0, 0] += 1e-6; np.savez(sys.argv[1], **d)" "$A/stage426/bias/S20_0_side.npz"; rm "$A"/stage426/{result.json,rule.txt}; read_it | tail -n 3
echo "== G3 provoked: one export of S holds other people"
f=$(ls "$A"/stage426/exports/*g09_own16w4*step20000.npz); cp "$f" ../keep.npz
$PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['ids_val'] = d['ids_val'][::-1]; np.savez(sys.argv[1], **d)" "$f"; again; read_it; grep "^[PST]: \|not read\|PILOT\|HELPS\|can't\|no gain" "$A/stage426/rule.txt" | cut -c1-260; cp ../keep.npz "$f"
echo "== G2 provoked: a run of T lost its DONE, and an export of S is missing: nothing can be read"
sed -i '/^DONE/d' "$A"/stage426/logs/*g05_fine16w4*.log; mv "$f" ../keep.npz; again; read_it; ls "$A/stage426/rule.txt" 2>&1 | tail -n 1
echo "TRIAL 426 END"
