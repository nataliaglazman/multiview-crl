#!/bin/bash
# Stage 384: the two CPU job scripts themselves, start to end, on made-up people in a folder laid out like the cluster's.   bash trial384r.sh WORK
# Changed for the rehearsal, on copies: 300 people of whom 80 are new, the checksums of made-up files, the number of processes. Everything else is the jobs' own.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R/adni" "$M/out/regional_pilot_20261028" "$W/bin"
cp $D/*.py "$R/"
for s in 344 339 330 328 331 323 318 317 305 281 260 251 187 208 90 371 375 376 384; do mkdir -p "$R/stage$s"; cp "$C/stage$s"/*.py "$C/stage$s"/*.json "$C/stage$s"/maps330.npz "$R/stage$s/" 2> /dev/null; done
mkdir -p "$R/stage304/quick" "$R/adni/stage212"; cp "$C"/stage304/quick/*.{py,json} "$R/stage304/quick/"
cp "$C"/stage384/{job_read384.sh,job_bias384.sh,rules_frozen.md} "$R/stage384/"
cp /data/natalia/stage384_trial/adni/stage212/parcels212.npz "$R/adni/stage212/"
cp -r "$C"/stage371/cluster_code/. "$R/"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
cd "$M" || exit 1
sed -i 's/= (48, 69, 68, 68), 982, 272/= (48, 69, 68, 68), 300, 80/' "$D/stage371/all371.py"; grep -q '300, 80' "$D/stage371/all371.py" || exit 1
mkdir -p "$D"/adni/{stage105,stage138,bank_n4_64,stage115/vendor/causallearn/search/ConstraintBased,stage115/vendor/causallearn/utils/PCUtils}
export A=$D/adni H=$D/stage384
P=$(eval "echo $(sed -n 's/^export PYTHONPATH=//p' "$D/stage384/job_read384.sh")")
if [ -n "${REUSE:-}" ]; then  # the made-up people of an earlier rehearsal, its reading pieces left behind
    for x in 267 273 330 352 371 375 376; do rm -rf "${D:?}/adni/stage$x"; cp -r "$REUSE/checkout/$D/adni/stage$x" "$D/adni/" || exit 1; done
    mkdir -p "$D/adni/stage384"; cp -r "$REUSE/checkout/$D/adni/stage384"/{features_*.npz,layers,ids.npy} "$D/adni/stage384/" || exit 1
    PYTHONPATH=$P "$PY" "$D/stage384/world384r.py" extra "$M" > "$W/make.log" 2>&1 || { tail -5 "$W/make.log"; exit 1; }
else PYTHONPATH=$P "$PY" "$D/stage384/world384r.py" make "$M" > "$W/make.log" 2>&1 || { tail -5 "$W/make.log"; exit 1; }
fi
"$PY" - "$D" <<'END' || exit 1
import hashlib, sys
from pathlib import Path
D = Path(sys.argv[1]); sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
for name in ("read", "bias"):
    job = D / f"stage384/job_{name}384.sh"; lines = job.read_text().splitlines()
    for i, x in enumerate(lines):
        if x.startswith("check $") or x.startswith("check eval"):
            _, path, old = x.split(); real = Path(path.replace("$A", str(D / "adni")).replace("$D", str(D)).replace("$H", str(D / "stage384")))
            if not real.exists(): real.parent.mkdir(parents=True, exist_ok=True); real.write_text("made-up\n")
            if "/adni" in str(real) or real.name == "all371.py": lines[i] = f"check {path} {sha(real)}"
            else: assert sha(real) == old, (path, "is not the cluster's")
    text = "\n".join(lines) + "\n"
    for form, old in (("stage371/parts/bias_F16", "fa43eff79481"), ("stage371/parts/bias_Ap", "1571ba068b7f"), ("stage376/parts/bias_FV", "39f086204ab4")):
        h = hashlib.sha256(b"".join((D / f"adni/{form}_{h}_{i}.npz").read_bytes() for h in ("T1", "FLAIR", "side") for i in range(18))).hexdigest()[:12]
        text = text.replace(old, h)
    job.write_text(text.replace("--jobs 14", "--jobs 7").replace("--jobs 10", "--jobs 5").replace("xargs -P 8", "xargs -P 6"))
END
printf '#!/bin/bash\ncase "$1" in */read384.py | */recount384.py) exec %s %s/stage384/world384r.py driver "$@" ;; esac\nexec %s "$@"\n' "$PY" "$D" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH
for j in read bias; do SECONDS=0; bash "$D/stage384/job_${j}384.sh" > "$W/$j.log" 2>&1; echo "$j: $SECONDS s: $(tail -n 1 "$W/$j.log")"; done
