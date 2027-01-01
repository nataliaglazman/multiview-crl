#!/bin/bash
# Stage 427's training job script itself on made-up scans (32 voxels, processor only): a kill after a save, a third start, spoilt inputs.   bash trialt427.sh WORK
set -uo pipefail
# On the cluster (rehearse427.sh) ROOT, C and PY come from outside.
S=$(cd "$(dirname "$0")" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage427,stage421,stage415,stage313,stage276,stage90,adni/logs,adni/runs} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local427.py,warm.py,whole427.py,job_train427.sh} "$R/stage427/"; cp "$C"/stage421/{local421.py,warm.py,whole421.py} "$R/stage421/"; cp "$C"/stage313/warm.py "$R/stage313/"; cp "$C"/stage415/local415.py "$R/stage415/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$WIDTH" "$R/stage90/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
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
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole42?.py" train"|*stage313/warm.py*) exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
printf '#!/bin/bash\necho made-up card, 32768 MiB\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:.
export S427_STEPS=1200 S427_EVERY=120 S427_REBUILD=100 S427_NEAR=9 S427_SLOWEST=100 S427_BOXES_SHA=$(sha256sum $D/stage421/boxes421.npz | cut -c1-12)
F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42"
E=codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s42 CE=codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42
G="$F --recon-only --one-scan-type-at-a-time"
PYTHONPATH=$D/stage313:$D/stage90:$D:$SHIM python $D/stage313/warm.py $A/bank_n4_192 $A/runs/adni_n4_192_$E cold 1200 120 $G > $A/logs/adni_n4_192_$E.log 2>&1; echo "partner: $(tail -n 1 $A/logs/adni_n4_192_$E.log | cut -c1-200)"
S421_BOXES=$D/stage421/boxes421.npz PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM python $D/stage421/whole421.py train 4 $A/bank_n4_192 $A/runs/adni_n4_192_$CE cold 600 60 $F > $A/logs/adni_n4_192_$CE.log 2>&1; echo "stage 421: $(tail -n 1 $A/logs/adni_n4_192_$CE.log | cut -c1-200)"
job() { bash $D/stage427/job_train427.sh "$@"; }
last() { tail -n 1 | cut -c1-260; }
O=$A/stage427 RUN=adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s42
setsid bash $D/stage427/job_train427.sh 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 18000); do grep -qaE '^step +1050 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed at step 1,050 or after; seconds kept: $(cat $O/seconds_s42)"
job 42 >> "$W/job.log" 2>&1; cut -c1-400 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; job 42 | last; ls $O/exports
part=$(python -c "import json; print(format(json.load(open('$O/share_s42.json'))['share'], '.6g'))")
S421_BOXES=$D/stage421/boxes421.npz PYTHONPATH=$D/stage427:$D/stage415:$D/stage90:$D:$SHIM python $D/stage427/whole427.py train share=$part $A/bank_n4_192 "$W/unbroken_own256share_j3_s42" cold 1200 120 $G > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_01200.pt','$W/unbroken_own256share_j3_s42/model_01200.pt')]
print('keys', list(a)); print('stopped and continued = unbroken:', all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()), all(torch.equal(v, b['small'][k]) for k, v in a['small'].items()))"
again() { rm -rf $O/DONE_s42 $O/repeat_s42.json $O/repeat; }
again; echo "TOO SLOW: $(S427_SLOWEST=0.0001 job 42 | last)"
again; echo "TOO SLOW for its time: $(S427_LIMIT=$(($(cat $O/seconds_s42) + 700)) job 42 | last)"
sed -i.keep -E 's/^(step +250 .* recon )[0-9.]+/\19.999/' $A/logs/adni_n4_192_$E.log; again; echo "SPOILT partner's loss: $(job 42 | last)"; mv $A/logs/adni_n4_192_$E.log.keep $A/logs/adni_n4_192_$E.log
sed -i.keep 's/"seed": "42"/"seed": "42", "extra": "1"/' $A/runs/adni_n4_192_$E/report.json; echo "SPOILT partner's settings: $(job 42 | last)"; mv $A/runs/adni_n4_192_$E/report.json.keep $A/runs/adni_n4_192_$E/report.json
echo "SPOILT boxes: $(S427_BOXES_SHA=000000000000 job 42 | last)"
echo x >> $D/stage427/NOTES.md; echo "SPOILT rules: $(job 42 | last)"
