#!/bin/bash
# Stage 454: the job itself on made-up people, as stage 453's trial453.sh.   bash trial454.sh WORK
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; D=out/burden_feasibility_20261102; FROM=/data/natalia/stage416_trial/r/checkout
export PY=/home/ng24/miniconda3/envs/monai_env/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W/checkout/$D/adni/stage384/local" "$W/bin"; cd "$W/checkout" || exit 1
for f in "$FROM"/*; do [ "$(basename "$f")" = out ] || ln -sfn "$f" .; done
for f in "$FROM"/out/*; do [ "$(basename "$f")" = burden_feasibility_20261102 ] || ln -sfn "$f" out/; done
for f in "$FROM/$D"/*; do case "$(basename "$f")" in adni|stage426|stage453|stage454) ;; *) ln -sfn "$f" "$D/" ;; esac; done
for f in bank_n4_64 stage105 stage115 stage138 stage212; do ln -sfn "$FROM/$D/adni/$f" "$D/adni/"; done
cp "$FROM/$D/adni/stage384/local/people.npz" "$D/adni/stage384/local/"
export A=$D/adni H=$D/stage454; mkdir -p "$H"; mkdir -p "$D/stage453"; cp "$HERE/../stage453/read453.py" "$D/stage453/"
fresh() { rm -rf "${A:?}/stage454"; cp "$HERE"/{RULES.md,read454.py,world454.py,job454.sh} "$H/"; (cd "$H" && sha256sum RULES.md read454.py > files.sha256); sed 's/^[0-9a-f]*  //' "$HERE/inputs.sha256" > "$W/names"; (cd "$A" && xargs sha256sum < "$W/names") > "$H/inputs.sha256"
    $PY - "$H/job454.sh" "$D" <<'END'
import hashlib, re, sys
from pathlib import Path
job, D = Path(sys.argv[1]), sys.argv[2]
def one(m):
    f = Path(m[1].replace("$A", D + "/adni").replace("$D", D)); now = hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else "missing"
    if now != m[2]: print("made-up or changed for the rehearsal:", f.name)
    return f"check {m[1]} {now}" if f.exists() else ""
job.write_text(re.sub(r"^check (\S+) (\w+)$", one, job.read_text(), flags=re.M).replace("--jobs 14", "--jobs 3").replace("--jobs 12", "--jobs 3").replace("--jobs 8", "--jobs 3"))
END
}
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job454.sh")")
printf '#!/bin/bash\ncase "$1" in */read454.py) exec %s %s/world454.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
job() { SECONDS=0; PATH=$W/bin:$PATH bash "$H/job454.sh" | cut -c1-500; echo "$SECONDS s"; }
again() { (cd "$A" && xargs sha256sum < "$W/names") > "$H/inputs.sha256"; }
for world in ${WORLDS:-same apart}; do
    echo "== WORLD $world"; cp "$HERE"/{read454.py,world454.py} "$H/"; rm -rf "$A"/{reference,stage330,stage426,stage421,stage276,stage453}; PYTHONPATH=$P $PY "$H/world454.py" make "$A" $world || exit 1
    fresh; job; cat "$A/stage454/rule.txt"
done
echo "== stage 421's bias was another one: gate 3 must fail"
f="$A/stage421/bias_run/bias/n1_0_side.npz"; cp "$f" "$W/keep.npz"
$PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['usual'][0, 0] += .01; np.savez(sys.argv[1], **d)" "$f"; again; rm "$A"/stage454/{result.json,rule.txt}; job | tail -n 2; ls "$A/stage454/rule.txt" 2>&1 | tail -n 1; cp "$W/keep.npz" "$f"
echo "== a bias rests on another code's readings: gate 4 must fail"; again
cp "$A/stage454/bias/R42_0_side.npz" "$A/stage454/bias/R42+n42_0_side.npz"; job | tail -n 2
echo "== stage 453 read something else: gate 2 must fail"
$PY -c "import numpy as np, sys; x = np.load(sys.argv[1]); x[5, 7] += .01; np.save(sys.argv[1], x)" "$A/stage453/parts/all_R1+n1_0_T1.npy"; again; job | tail -n 2
echo "== a code holds its people in another order: gate 1 must fail"
f="$A/stage330/joined/F16_s1.npz"; $PY -c "import numpy as np, sys; d = dict(np.load(sys.argv[1])); d['ids_val'] = d['ids_val'][::-1]; np.savez(sys.argv[1], **d)" "$f"; again; rm -rf "$A/stage454"; job | tail -n 2
echo "TRIAL 454 END"
