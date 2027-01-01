#!/bin/bash
# Stage 420's training job script itself on made-up scans (32 voxels, processor only): own and auto, a kill after a save, a third start, spoilt inputs.   bash trialt420.sh WORK
set -uo pipefail
# On the cluster (rehearse420.sh) ROOT, C and PY come from outside.
S=$(cd "$(dirname "$0")" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage420,stage415,stage333,stage305,stage301,stage228,stage90,adni/logs,adni/runs,adni/stage212} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local420.py,warm.py,whole420.py,job_train420.sh} "$R/stage420/"; cp "$C"/stage415/{local415.py,whole415.py,warm.py} "$R/stage415/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp "$WIDTH" "$R/stage90/"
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
np.savez(a / "stage212/parcels212.npz", GEO256=(at[:, None, None] * 4 + at[None, :, None] * 2 + at[None, None, :]).astype(np.int16))
EOT
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole4[12][05].py" train"|*whole333.py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage420 SHIM=out/regional_pilot_20261028/shim:.
export S420_NEAR=3 S420_STEPS=500 S420_EVERY=50 S420_SAVE=50 S420_REBUILD=100 S420_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
N=adni_n4_96_codebatch_predict0_ E=c512_20k_j1p5
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every 50"
REST=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
for x in "aeenc " "aerecon --recon-only"; do r=${N}${E}_${x%% *}_scanonly_s42
    PYTHONPATH=$D/stage301:$REST python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$r cold 500 50 $F ${x#* } > $A/logs/$r.log 2>&1; echo "partner: $(tail -n 1 $A/logs/$r.log)"; done
r=${N}small256w4_${E}_aeenc_scanonly_s42; S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage415:$REST python $D/stage415/whole415.py train 4 $A/bank_n4_96 $A/runs/$r cold 500 50 $F > $A/logs/$r.log 2>&1; echo "stage 415's: $(tail -n 1 $A/logs/$r.log)"
job() { bash $D/stage420/job_train420.sh "$@"; }
last() { tail -n 1 | cut -c1-260; }
R1=${N}own256w4_${E}_aeenc_scanonly_s42 R2=${N}own256share_${E}_aerecon_scanonly_s42
setsid bash $D/stage420/job_train420.sh auto 42 second 3000 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 9000); do [ -e $A/runs/$R2/model_00200.pt ] && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed after step 200; seconds kept: $(cat $O/seconds_auto_s42)"
job auto 42 second 3000 >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -c '^resumed at step' $A/logs/$R2.log
job own 42 second 3000 | cut -c1-330; job own 42 second 3000 | last; ls $O/exports
part=$("$PY" -c "import json; print(format(json.load(open('$O/share_s42.json'))['share'], '.6g'))")
S415_BOXES=$A/stage212/parcels212.npz PYTHONPATH=$D/stage420:$D/stage415:$REST python $D/stage420/whole420.py train share=$part second $A/bank_n4_96 "$W/unbroken_own256share_j1p5_s42" cold 500 50 $F --recon-only > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$R2/model_00500.pt','$W/unbroken_own256share_j1p5_s42/model_00500.pt')]
print('stopped and continued = unbroken:', all(torch.equal(a[p][k],b[p][k]) for p in ('model','small') for k in a[p]), 'weight now', float(a['small']['now']))"
rm $O/DONE_own_s42; echo "SPOILT look (asked same, trained second): $(job own 42 same 3000 | last)"
echo "TIME USED UP: $(job own 42 second 30 | last)"
sed -i.keep -E 's/^(step +250 global [0-9.]+ recon )[0-9.]+/\19.999/' $A/logs/${N}${E}_aerecon_scanonly_s42.log; rm $O/repeat_auto_s42.json $O/DONE_auto_s42; echo "SPOILT partner's rebuilding loss: $(job auto 42 second 3000 | last)"; mv $A/logs/${N}${E}_aerecon_scanonly_s42.log.keep $A/logs/${N}${E}_aerecon_scanonly_s42.log
rm $O/share_s42.json; "$PY" - "$A/runs/$r/report.json" <<'EOT'
import json, sys
d = json.load(open(sys.argv[1]))
for h in d["history"]:
    if h["step"]: h["loss"]["small"] *= 100
json.dump(d, open(sys.argv[1], "w"))
EOT
echo "SPOILT stage 415's logged losses: $(job auto 42 second 3000 | last)"
echo x >> $D/stage420/NOTES.md; echo "SPOILT rules: $(job own 42 second 3000 | last)"
