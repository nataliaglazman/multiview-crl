#!/bin/bash
# Stage 457: the job itself on made-up people, as stage 453's trial453.sh.   bash trial457.sh WORK
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; D=out/burden_feasibility_20261102; FROM=/data/natalia/stage416_trial/r/checkout
export PY=/home/ng24/miniconda3/envs/monai_env/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo 600 > /proc/self/oom_score_adj
mkdir -p "$W/checkout/$D/adni/stage384/local" "$W/bin"; cd "$W/checkout" || exit 1
for f in "$FROM"/*; do [ "$(basename "$f")" = out ] || ln -sfn "$f" .; done
for f in "$FROM"/out/*; do [ "$(basename "$f")" = burden_feasibility_20261102 ] || ln -sfn "$f" out/; done
for f in "$FROM/$D"/*; do case "$(basename "$f")" in adni|stage426|stage453|stage457) ;; *) ln -sfn "$f" "$D/" ;; esac; done
for f in bank_n4_64 stage105 stage115 stage138 stage212; do ln -sfn "$FROM/$D/adni/$f" "$D/adni/"; done
cp "$FROM/$D/adni/stage384/local/people.npz" "$D/adni/stage384/local/"
export A=$D/adni H=$D/stage457; mkdir -p "$H"; mkdir -p "$D/stage453"; cp "$HERE/../stage453/read453.py" "$D/stage453/"
fresh() { rm -rf "${A:?}/stage457"; cp "$HERE"/{RULES.md,read457.py,world457.py,job457.sh} "$H/"; (cd "$H" && sha256sum RULES.md read457.py > files.sha256); sed 's/^[0-9a-f]*  //' "$HERE/inputs.sha256" > "$W/names"; (cd "$A" && xargs sha256sum < "$W/names") > "$H/inputs.sha256"
    $PY - "$H/job457.sh" "$D" <<'END'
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
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$HERE/job457.sh")")
printf '#!/bin/bash\ncase "$1" in */read457.py) exec %s %s/world457.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$H" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
job() { SECONDS=0; PATH=$W/bin:$PATH bash "$H/job457.sh" | cut -c1-500; echo "$SECONDS s"; }
again() { (cd "$A" && xargs sha256sum < "$W/names") > "$H/inputs.sha256"; }
PYTHONPATH=$P:$HERE $PY "$HERE/test457.py" || exit 1
for world in ${WORLDS:-same auto ours}; do
    echo "== WORLD $world"; cp "$HERE"/{read457.py,world457.py} "$H/"; rm -rf "$A"/{reference,stage330,stage421,stage454,stage352,stage427,stage384/parts}; PYTHONPATH=$P $PY "$H/world457.py" make "$A" $world || exit 1
    fresh; job; cat "$A/stage457/rule.txt"
done
bad() { # WHAT FILE CODE: the fault, then the job's last step again
    echo "== $1"; cp "$A/$2" "$W/keep"; $PY -c "import numpy as np, sys; f = sys.argv[1]; $3" "$A/$2"; again; rm -f "$A"/stage457/{result.json,rule.txt}; job | tail -n 2; ls "$A/stage457/rule.txt" 2>&1 | tail -n 1 | cut -c1-80; cp "$W/keep" "$A/$2"; }
bad "gate 2, a reading of stage 454" "stage454/parts/all_n1_0_T1.npy" "x = np.load(f); x[3, 3] += .01; np.save(f, x)"
bad "gate 2, its bias" "stage454/bias/R1+n1_0_side.npz" "d = dict(np.load(f)); d['usual'][0, 0] += .01; np.savez(f, **d)"
bad "gate 3, stage 384's autoencoder" "stage384/parts/all_Ra_0_side.npy" "x = np.load(f); x[3, 3] += .01; np.save(f, x)"
bad "gate 4, stage 427's reading" "stage427/parts/b2.npz" "d = dict(np.load(f)); d['side'][0, 0] += .01; np.savez(f, **d)"
bad "gate 5, a bias of another code" "stage457/bias/E+b1_0_side.npz" "d = dict(np.load(f)); d['unread'][0, 0] += .01; np.savez(f, **d)"
b=$(cd "$A" && ls stage427/exports/*s2_step20000.npz)
for fault in "d['ids_val'] = d['ids_val'][::-1]" "d['meta'] = str(d['meta']).replace('20000', '19000')" "d['code_test'] = d['code_test'][:, :, :500]"; do
    rm -rf "$A/stage457"; bad "gate 1, $fault" "$b" "d = dict(np.load(f)); $fault; np.savez(f, **d)"
done
echo "TRIAL 457 END"
