#!/bin/bash
# Stage 380: the job script itself, start to end, on made-up people in a folder laid out like the cluster's.   bash trial380.sh WORK
# Changed for the rehearsal, on copies: 160 people of whom 40 are new, ten studies a measure, check 7's limits (few people are noisy), the checksums of made-up files, NP processes with one thread. Everything else is the job's own.
# REUSE=FOLDER takes the made-up people of an earlier rehearsal. PY, STUB: another Python, and folders at the end of its path (a machine without torch).
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 NP=${NP:-6} STUB=${STUB:-}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R/adni" "$M/out/regional_pilot_20261028" "$W/bin"
cp $D/*.py "$R/"
for s in 344 339 328 331 323 318 305 281 260 251 187 208 90 371 380; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$R/stage$s/" 2> /dev/null; done
mkdir -p "$R/stage304/quick"; cp "$C"/stage304/quick/*.{py,json} "$R/stage304/quick/"
cp "$C"/stage380/{job380.sh,rules_frozen.md} "$R/stage380/"
cp -r "$C"/stage371/cluster_code/. "$R/"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
sed -i 's/= (48, 69, 68, 68), 982, 272/= (48, 69, 68, 68), 160, 40/' "$D/stage371/all371.py"; grep -q '160, 40' "$D/stage371/all371.py" || exit 1
sed -i 's/^K = 100 /K = 10 /' "$D/stage304/quick/bias304.py"; grep -q '^K = 10 ' "$D/stage304/quick/bias304.py" || exit 1
sed -i 's/^STUDIES, LIGHTER, SHARES = 100,/STUDIES, LIGHTER, SHARES = 10,/' "$D/stage380/refit380.py"; grep -q 'SHARES = 10,' "$D/stage380/refit380.py" || exit 1
sed -i 's/ROUND, NOISE, SUM = 0.02, 1e-9, 1e-6, 1e-5, 0.01,/ROUND, NOISE, SUM = 0.02, 1e-9, 1e-6, 1e-5, 0.03,/; s/for v in others) <= 1}/for v in others) <= 3}/' "$D/stage380/rest380.py"; grep -q '1e-5, 0.03,' "$D/stage380/rest380.py" && grep -q 'others) <= 3}' "$D/stage380/rest380.py" || exit 1
mkdir -p "$D"/adni/{stage105,stage138,bank_n4_64,stage115/vendor/causallearn/search/ConstraintBased,stage115/vendor/causallearn/utils/PCUtils}
export A=$D/adni H=$D/stage380
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage380/job380.sh")")${STUB:+:$STUB}
if [ -n "${REUSE:-}" ]; then cmp "$REUSE/checkout/$D/stage380/world380.py" "$D/stage380/world380.py" && cp -r "$REUSE/checkout/$D/adni"/{stage371,stage330,stage333,stage317,stage323b,stage323c} "$A/" || exit 1
else
    PYTHONPATH=$P "$PY" "$D/stage380/world380.py" make "$M" > "$W/make.log" 2>&1 || { tail -5 "$W/make.log"; exit 1; }
fi
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
f = D / "stage380/rest380.py"; g = D / "stage371/all371.py"
for path, old in [("stage317/codes/W512_s0.npz", "d9505d826a28")] + [(f"stage330/joined/F16_s{s}.npz", h) for s, h in ((42, "8e14e1679c13"), (1, "728fb4f9e34c"), (2, "7fa6fdb5dec1"))]:
    for x in (f, g):
        x.write_text(x.read_text().replace(old, sha(D / "adni" / path)))
job = D / "stage380/job380.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): real.parent.mkdir(parents=True, exist_ok=True); real.write_text("made-up\n")
        if "/adni" in str(real) or real.name in ("all371.py", "bias304.py", "rest380.py", "refit380.py"): lines[i] = f"check {path} {sha(real)}"
        else: assert sha(real) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines) + "\n")
END
parts() { for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/stage371/parts/bias_$1_${h}_$i.npz"; done; done; }
w() { for i in 0 1 2 3 4 5; do echo "$A/$1_W_${i}of6.npz"; done; }
sha() { cat "$@" | sha256sum | cut -c1-12; }
sed -i "s/fa43eff79481/$(sha $(parts F16))/; s/bfa9bd8822eb/$(sha $(parts Se))/; s/e4a79952e6be/$(sha $(w stage323b/parts/best_both))/; s/8d6004ed47ad/$(sha $(w stage323c/parts/best_T1))/; s/aa0270d1d9cc/$(sha $(w stage323c/parts/best_FLAIR))/" "$D/stage380/job380.sh"
sed -i "s/xargs -P 14/xargs -P $NP/; s/OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2/OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1/" "$D/stage380/job380.sh"
printf '#!/bin/bash\nexport PYTHONPATH=$PYTHONPATH%s\ncase "$1" in */rest380.py | */refit380.py) exec %s %s/stage380/world380.py driver "$@" ;; esac\nexec %s "$@"\n' "${STUB:+:$STUB}" "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
time bash "$D/stage380/job380.sh" > "$W/job.log" 2>&1
tail -n 1 "$W/job.log"
