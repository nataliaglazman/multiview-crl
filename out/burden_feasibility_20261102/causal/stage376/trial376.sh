#!/bin/bash
# Stage 376: the job script itself, start to end, on made-up people in a folder laid out like the cluster's.   bash trial376.sh WORK
# Changed for the rehearsal, on copies: 24-unit codes, 300 people of whom 80 are new, the checksums of made-up files, 7 processes. REUSE=FOLDER takes the made-up people of an earlier rehearsal. Everything else is the job's own.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R/adni" "$M/out/regional_pilot_20261028" "$W/bin"
cp $D/*.py "$R/"
for s in 344 339 328 331 323 318 305 281 260 251 187 208 90 371 376; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$R/stage$s/" 2> /dev/null; done
mkdir -p "$R/stage304/quick"; cp "$C"/stage304/quick/*.{py,json} "$R/stage304/quick/"
cp "$C"/stage376/{job376.sh,rules_frozen.md,amendment_frozen.md} "$R/stage376/"
cp -r "$C"/stage371/cluster_code/. "$R/"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
sed -i 's/= (48, 69, 68, 68), 982, 272/= (48, 69, 68, 68), 300, 80/' "$D/stage371/all371.py"; grep -q '300, 80' "$D/stage371/all371.py" || exit 1
mkdir -p "$D"/adni/{stage105,stage138,bank_n4_64,stage115/vendor/causallearn/search/ConstraintBased,stage115/vendor/causallearn/utils/PCUtils}
export A=$D/adni H=$D/stage376
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage376/job376.sh")")
if [ -n "${REUSE:-}" ]; then cmp "$REUSE/checkout/$D/stage376/world376.py" "$D/stage376/world376.py" && cp -r "$REUSE/checkout/$D/adni"/{stage371,stage375} "$A/" && cp "$REUSE/checkout/$D/stage376/codes376.json" "$D/stage376/" || exit 1
else PYTHONPATH=$P "$PY" "$D/stage376/world376.py" make "$M" > "$W/make.log" 2>&1 || { tail -5 "$W/make.log"; exit 1; }
fi
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
job = D / "stage376/job376.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $") or x.startswith("check eval"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): real.parent.mkdir(parents=True, exist_ok=True); real.write_text("made-up\n")
        if "/adni" in str(real) or real.name in ("all371.py", "codes376.json"): lines[i] = f"check {path} {sha(real)}"
        else: assert sha(real) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines) + "\n")
END
now=$(eval "$(grep '^saved=' "$D/stage376/job376.sh")"; cat $saved | sha256sum | cut -c1-12)
sed -i "s/fa43eff79481/$now/; s/xargs -P 14/xargs -P 7/" "$D/stage376/job376.sh"
printf '#!/bin/bash\ncase "$1" in */score376.py | */refit376.py) exec %s %s/stage376/world376.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
time bash "$D/stage376/job376.sh" > "$W/job.log" 2>&1
tail -n 1 "$W/job.log"
