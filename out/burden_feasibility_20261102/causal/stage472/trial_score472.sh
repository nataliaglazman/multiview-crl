#!/bin/bash
# Stage 472: the scoring job itself on made-up people, in a new folder.   bash trial_score472.sh NEW_FOLDER
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=${1:?} D=out/burden_feasibility_20261102 FROM=/data/natalia/stage466_trial/adds/checkout J=6
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PY=/home/ng24/miniconda3/envs/monai_env/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 S425_STUDIES=4
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W/checkout/$D/adni/stage425/codes" "$W/bin" "$W/checkout/$D/stage472"; W=$(cd "$W" && pwd); cd "$W/checkout" || exit 1
for f in "$FROM"/*; do [ "$(basename "$f")" = out ] || ln -s "$(readlink -f "$f")" .; done
for f in "$FROM"/out/*; do [ "$(basename "$f")" = burden_feasibility_20261102 ] || ln -s "$(readlink -f "$f")" out/; done
for f in "$FROM/$D"/*; do case "$(basename "$f")" in adni|stage466) ;; *) ln -s "$(readlink -f "$f")" "$D/" ;; esac; done
ln -s "$HERE/../stage466" "$D/stage466"
for f in bank_n4_64 stage105 stage115 stage138; do ln -s "$(readlink -f "$FROM/$D/adni/$f")" "$D/adni/"; done
export A=$W/checkout/$D/adni H=$W/checkout/$D/stage472; O=$A/stage472
cp "$FROM/$D/adni/stage425/people.npz" "$A/stage425/"; cp "$FROM/$D"/adni/stage425/codes/[nr]*.npz "$A/stage425/codes/"
mkdir -p "$A/stage460" && cp "$A/stage425/people.npz" "$A/stage460/"
cp "$HERE"/{RULES.md,score472.py,again472.py,export472.py,job_export472.sh,job_score472.sh,export_inputs.sha256} "$H/"
again() { (cd "$A" && awk '{print $2}' "$HERE/inputs.sha256" | xargs sha256sum) > "$H/inputs.sha256"; (cd "$H" && sha256sum RULES.md score472.py again472.py > files.sha256); }
P=$(A=$D/adni H=$D/stage472; eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job_score472.sh")")
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
PYTHONPATH=$P $PY "$HERE/world472.py" "$A" | tail -n 1
[ -e "$A/stage460/bias/b2.npz" ] || { echo "the world is not whole"; exit 1; }
again
$PY - "$H/job_score472.sh" "$D" "$J" <<'END'
import hashlib, re, sys
from pathlib import Path
job, D, J = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D)); now = hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f)
    return f"check {m[1]} {now}" if f.exists() else ""
s = re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M)
s = re.sub(r"^\[ (-z \"\$\{S425|! -e \"\$A/stage472_world).*\n", "", s, flags=re.M)
job.write_text(re.sub(r"--jobs \d+", f"--jobs {J}", s).replace('"$O" "$A" 14', f'"$O" "$A" {J}'))
END
job() { SECONDS=0; PATH=$W/bin:$PATH bash "$H/job_score472.sh" | cut -c1-700; echo "$SECONDS s"; }
job; cut -c1-220 "$O/rule.txt" | head -60
bad() { # WHAT FILE CODE
    echo "== $1"; cp "$A/$2" "$W/keep"; $PY -c "import numpy as np, sys; f = sys.argv[1]; d = dict(np.load(f)); $3; np.savez(f, **d)" "$A/$2"; again; mv "$O" "$W/away$((++n))"; mkdir -p "$O"; cp -r "$W/away$n/codes" "$O/"; [ -n "${4:-}" ] || cp -r "$W/away$n/parts" "$O/"; job | tail -n 2 | cut -c1-400; ls "$O/answers.txt" 2>&1 | grep -o 'No such.*\|answers.txt$'; cp "$W/keep" "$A/$2"; rm "$W/keep"; }
n=0
bad "check 1, a known reading of AW changed" "stage460/parts/b1.npz" "d['all'] = d['all'] + .01"
bad "check 3, one reading of the first program off" "stage472/parts/AE1.npz" "d['all'] = d['all'] + .001"
bad "AP with its people in another order" "stage472/codes/d42.npz" "d['code'], d['rows'], d['study'] = d['code'][:, ::-1], d['rows'][::-1], d['study'][::-1]" new
cp "$W/away1/codes/d42.npz" "$O/codes/"
echo "TRIAL 472 score END"
