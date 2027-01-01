#!/bin/bash
# Stage 371: the job script itself, start to end, on made-up people in a folder laid out like the cluster's.   bash trial371.sh WORK
# REUSE=FOLDER takes the made-up people of an earlier trial instead of making them again (they depend on world371.py and the seeds only).
# Changed for the trial, by sed on copies: 24-unit codes (512), 300 people (982), forty studies a measure (world371.py), the checksums of made-up files, and gate G4 and G5's limits, as few people and studies are noisy.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
M=$W/checkout R=$W/checkout/$D A=$W/checkout/$D/adni
mkdir -p "$R/stage371" "$A" "$M/out/regional_pilot_20261028" "$W/bin"
cp $D/*.py "$R/"
for s in 344 339 328 331 323 318 305 281 260 251 187 208 90; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$R/stage$s/" 2> /dev/null; done
mkdir -p "$R/stage304/quick"; cp "$C"/stage304/quick/*.{py,json} "$R/stage304/quick/"
cp "$C"/stage371/{all371.py,recount371.py,measures371.json,rules371.md,world371.py,job371.sh} "$R/stage371/"
cp -r "$C"/stage371/cluster_code/. "$R/"  # the five helper files whose cluster copy is older than this PC's, or missing here
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
P=$D/stage371:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.
sed -i 's/UNITS = {k: 64 if k == "PC64" else 512/UNITS = {k: 8 if k == "PC64" else 24/; s/, CONTROL, TRUE, RULE, MOVE, NEAR = 1e-6, 1e-5, 0.02, 0.02,/, CONTROL, TRUE, RULE, MOVE, NEAR = 1e-6, 1e-5, 0.05, 0.08,/; s/PEOPLE, NEW_PEOPLE, CHUNKS, OLD_CHUNKS = (48, 69, 68, 68), 982, 272/PEOPLE, NEW_PEOPLE, CHUNKS, OLD_CHUNKS = (48, 69, 68, 68), 300, 80/' "$D/stage371/all371.py"
grep -q 'else 24' "$D/stage371/all371.py" && grep -q '0.05, 0.08' "$D/stage371/all371.py" && grep -q '300, 80' "$D/stage371/all371.py" || { echo "the trial's changes did not take"; exit 1; }
mkdir -p "$D"/adni/{stage105,stage138,bank_n4_64,stage115/vendor/causallearn/search/ConstraintBased,stage115/vendor/causallearn/utils/PCUtils}
if [ -n "${REUSE:-}" ]; then cmp "$REUSE/checkout/$D/stage371/world371.py" "$D/stage371/world371.py" && cp -r "$REUSE/checkout/$D/adni/." "$A/" && ls "$A" | grep -q stage371 && exit 1
else PYTHONPATH=$P "$PY" "$D/stage371/world371.py" make "$M" > "$W/make.log" 2>&1 || { tail -5 "$W/make.log"; exit 1; }
fi
"$PY" - "$D" <<'END'
import hashlib, re, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
f = D / "stage371/all371.py"; text = f.read_text(); space = {}
sys.path[:0] = []
import importlib.util
names = re.findall(r'"([0-9a-f]{12})"', text)
import os
spec = importlib.util.spec_from_file_location("all371", f)
for q in "stage344 stage339 stage328 stage331 stage323 stage318 stage305 stage304/quick stage281 stage260 stage251 stage187 stage208 stage90 .".split(): sys.path.append(str(D / q))
sys.path += ["out/regional_pilot_20261028/shim", "."]
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for runs in m.FILES.values():
    for path, old in runs:
        assert text.count(old) == 1; text = text.replace(old, sha(D / "adni" / path))
f.write_text(text)
job = D / "stage371/job371.sh"; lines = job.read_text().splitlines()
for i, x in enumerate(lines):
    if x.startswith("check $"):
        _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)))
        if not real.exists(): real.parent.mkdir(parents=True, exist_ok=True); real.write_text("made-up\n")
        if "/adni" in str(real) or "/stage371/" in str(real): lines[i] = f"check {path} {sha(real)}"
        else: assert sha(real) == old, (path, "is not the cluster's")
job.write_text("\n".join(lines) + "\n")
END
[ $? = 0 ] || exit 1
now=$(A=$D/adni; eval "$(grep '^saved=' "$D/stage371/job371.sh")"; cat $saved | sha256sum | cut -c1-12)
sed -i "s/= \"[0-9a-f]\{12\}\" \] || stop \"the saved parts/= \"$now\" ] || stop \"the saved parts/" "$D/stage371/job371.sh"
printf '#!/bin/bash\ncase "$1" in *all371.py) exec %s %s/stage371/world371.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
sed -i "s/xargs -P 14/xargs -P 8/" "$D/stage371/job371.sh"  # this PC's memory
time bash "$D/stage371/job371.sh" > "$W/job.log" 2>&1
tail -n 1 "$W/job.log"
grep -q 'ALL 253 DONE$' "$W/job.log" || exit 1
cp "$C/stage371/test371.py" "$D/stage371/"  # beside the trial's own copy of all371.py, which it imports
PYTHONPATH=$P "$PY" "$D/stage371/test371.py" "$A/stage371"
