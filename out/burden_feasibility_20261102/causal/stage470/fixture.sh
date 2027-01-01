#!/bin/bash
# Stage 464's training job script itself on made-up scans (32 voxels, processor only): a kill after a save, a third start, spoilt inputs.   bash trialt464.sh WORK
set -uo pipefail
# On the cluster (rehearse421.sh) ROOT, C and PY come from outside.
S=$(cd "$(dirname "$0")/../stage464" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage464,stage427,stage421,stage415,stage276,stage90,adni/logs,adni/runs} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local464.py,warm.py,whole464.py,job_train464.sh} "$R/stage464/"; cp "$C"/stage427/local427.py "$R/stage427/"; cp "$C"/stage415/local415.py "$R/stage415/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$WIDTH" "$R/stage90/"
for f in "$D"/*.py; do if [[ $f != */adni_width.py ]]; then cp "$f" "$R/"; fi; done; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" "$R/stage421/boxes421.npz" <<'EOT'
import sys
from pathlib import Path
import numpy as np
for name, seed in (("bank_n4_192", 4),):
    rng, n0 = np.random.default_rng(seed), 0
    b = Path(sys.argv[1]) / name; b.mkdir(); (b / "bank_meta.json").write_text("{}")
    for split, n in (("train", 160), ("val", 34), ("test", 34)):
        shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
        for view, sign in (("t1", 1), ("flair", -1)):
            np.save(b / f"{split}_{view}.npy", (sign * shared + 1.2 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
        np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
a, b = np.arange(32) // 4, np.arange(32) // 8
np.savez(sys.argv[2], GEO256=(a[:, None, None] * 32 + a[None, :, None] * 4 + b[None, None, :]).astype(np.int16))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole464.py" train"|*stage276/warm.py*) exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
printf '#!/bin/bash\necho made-up card, 32768 MiB\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:.

set -e
export XDG_CACHE_HOME=$W/cache MPLCONFIGDIR=$W/mpl
mkdir -p "$R/stage313"
cp "$C/stage313/warm.py" "$R/stage313/"
cp "$C"/stage427/{warm,whole427}.py "$R/stage427/"
F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42"
for k in aeenc5 aerecon5; do
    r=adni_n4_192_codebatch_predict0_c512_20k_j3_${k}_scanonly_s42
    extra=() parent=stage276
    if [[ $k == aerecon5 ]]; then parent=stage313; extra=(--recon-only --one-scan-type-at-a-time); fi
    PYTHONPATH=$D/$parent:$D/stage90:$D:$SHIM python $D/$parent/warm.py $A/bank_n4_192 $A/runs/$r cold 100 10 $F "${extra[@]}" > "$A/logs/$r.log" 2>&1
    tail -1 "$A/logs/$r.log"
done
