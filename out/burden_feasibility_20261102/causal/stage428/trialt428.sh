#!/bin/bash
# Stage 428's training job script itself on made-up scans (32 voxels, processor only): both kinds, two sizes, a kill after a save, a third start, spoilt inputs.   bash trialt428.sh WORK
set -uo pipefail
# On the cluster (rehearse428.sh) ROOT, C and PY come from outside.
S=$(cd "$(dirname "$0")" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage428,stage415,stage333,stage305,stage301,stage228,stage90,adni/logs,adni/runs,adni/stage212} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,check428.py,job_train428.sh} "$R/stage428/"; cp "$C"/stage415/{local415.py,warm.py,whole415.py} "$R/stage415/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$WIDTH" "$R/stage90/adni_width.py"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, rng, n0 = Path(sys.argv[1]), np.random.default_rng(4), 0
b = a / "bank_n4_96"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(b / f"{split}_{view}.npy", (sign * shared + 1.2 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(b / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)])); n0 += n
at = np.arange(32) // 16
np.savez(a / "stage212/parcels212.npz", GEO256=(at[:, None, None] * 4 + at[None, :, None] * 2 + at[None, None, :]).astype(int))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole415.py" train"|*whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage428 SHIM=out/regional_pilot_20261028/shim:.
export S428_STEPS=600 S428_EVERY=100 S428_SAVE=50 S428_REBUILD=100 S428_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5"
N=adni_n4_96_codebatch_predict0_ E=20k_j1p5_aeenc_scanonly_s42; REST=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
PYTHONPATH=$D/stage301:$REST python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/${N}c512_$E cold 600 100 $F --content-units 512 --resume-every 50 > $A/logs/${N}c512_$E.log 2>&1; echo "partner, one match: $(tail -n 1 $A/logs/${N}c512_$E.log)"
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage415:$REST python $D/stage415/whole415.py train 4 $A/bank_n4_96 $A/runs/${N}small256w4_c512_$E cold 600 100 $F --content-units 512 --resume-every 50 > $A/logs/${N}small256w4_c512_$E.log 2>&1; echo "partner, small matches: $(tail -n 1 $A/logs/${N}small256w4_c512_$E.log)"
job() { bash $D/stage428/job_train428.sh "$@"; }
last() { tail -n 1 | cut -c1-300; }
RUN=${N}small256w4_c1024_$E
setsid bash $D/stage428/job_train428.sh small 1024 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 18000); do [ -e $A/runs/$RUN/model_00200.pt ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed after step 200; seconds kept: $(cat $O/seconds_small_c1024_s42)"
job small 1024 42 >> "$W/job.log" 2>&1; cut -c1-420 "$W/job.log"; grep -c '^resumed at step' $A/logs/$RUN.log; job small 1024 42 | last
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage415:$REST python $D/stage415/whole415.py train 4 $A/bank_n4_96 "$W/unbroken_small256w4_j1p5_s42" cold 600 100 $F --content-units 1024 > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_00600.pt','$W/unbroken_small256w4_j1p5_s42/model_00600.pt')]
print('stopped and continued = unbroken:', all(torch.equal(a[p][k],b[p][k]) for p in ('model','small') for k in a[p]))"
job one 1024 42 | cut -c1-420; job one 64 42 | cut -c1-420; job small 64 42 | cut -c1-420; ls $O/exports
"$PY" -c "
import glob, json, numpy as np
for f in sorted(glob.glob('$O/exports/*.npz')): print(f[-60:], np.load(f)['code_test'].shape)
c = {k: json.load(open(f'$O/curves/{k}_c1024_s42.json'))['curve'][0]['heldout_loss'] for k in ('one', 'small')}; print('same start in both kinds:', c)"
rm $O/DONE_one_c64_s42; sed -i.keep 's/"content_units": "64"/"content_units": "128"/' $A/runs/${N}c64_$E/report.json; echo "SPOILT size: $(job one 64 42 | last)"; mv $A/runs/${N}c64_$E/report.json.keep $A/runs/${N}c64_$E/report.json
echo 4490 > $O/seconds_one_c64_s42; echo "TIME USED UP: $(job one 64 42 | last)"; echo 0 > $O/seconds_one_c64_s42
sed -i.keep -E 's/^(step +250 global )[0-9.]+/\19.999/' $A/logs/${N}c512_$E.log; rm $O/repeat_one_s42.json; echo "SPOILT partner's loss: $(job one 64 42 | last)"
echo "other size: $(job one 300 42 | last)"; echo x >> $D/stage428/NOTES.md; echo "SPOILT rules: $(job one 64 42 | last)"
