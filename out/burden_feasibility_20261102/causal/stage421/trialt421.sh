#!/bin/bash
# Stage 421's training job script itself on made-up scans (32 voxels, processor only): a kill after a save, a third start, another set of scans, spoilt inputs.   bash trialt421.sh WORK
set -uo pipefail
# On the cluster (rehearse421.sh) ROOT, C and PY come from outside.
S=$(cd "$(dirname "$0")" && pwd); C=${C:-$S/..}; cd "${ROOT:-$S/../../../..}" || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python} W=$1 T=${T:-2} WIDTH=${WIDTH:-/data/natalia/stage415_trial/in/adni_width.py}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage421,stage415,stage276,stage90,adni/logs,adni/runs} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,local421.py,warm.py,whole421.py,job_train421.sh} "$R/stage421/"; cp "$C"/stage415/local415.py "$R/stage415/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$WIDTH" "$R/stage90/"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" "$R/stage421/boxes421.npz" <<'EOT'
import sys
from pathlib import Path
import numpy as np
for name, seed in (("bank_n4_192", 4), ("bank_n4_192other", 5)):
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
printf '#!/bin/bash\nexport OMP_NUM_THREADS='$T' MKL_NUM_THREADS='$T' OPENBLAS_NUM_THREADS='$T'\ncase "$1 ${2:-}" in *whole421.py" train"|*stage276/warm.py*) exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
printf '#!/bin/bash\necho made-up card, 32768 MiB\n' > "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"
cp "${DET:-$C/stage301/det301.py}" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni SHIM=out/regional_pilot_20261028/shim:.
export S421_STEPS=1200 S421_EVERY=200 S421_REBUILD=100 S421_BOXES_SHA=$(sha256sum $D/stage421/boxes421.npz | cut -c1-12)
F="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 100 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42"
E=codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42
partner() { PYTHONPATH=$D/stage276:$D/stage90:$D:$SHIM python $D/stage276/warm.py $A/bank_n4_192$1 $A/runs/adni_n4_192$1_$E cold 1200 200 $F > $A/logs/adni_n4_192$1_$E.log 2>&1; echo "partner $1: $(tail -n 1 $A/logs/adni_n4_192$1_$E.log | cut -c1-200)"; }
partner ""
job() { bash $D/stage421/job_train421.sh "$@"; }
last() { tail -n 1 | cut -c1-260; }
O=$A/stage421 RUN=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42
setsid bash $D/stage421/job_train421.sh 42 > "$W/job.log" 2>&1 & pid=$!
for i in $(seq 9000); do grep -qaE '^step +1050 ' $A/logs/$RUN.log 2> /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep .2; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed at step 1,050 or after; seconds kept: $(cat $O/seconds_s42)"
job 42 >> "$W/job.log" 2>&1; cut -c1-330 "$W/job.log"; grep -a '^resumed' $A/logs/$RUN.log | cut -c1-120; job 42 | last; ls $O/exports
S421_BOXES=$D/stage421/boxes421.npz PYTHONPATH=$D/stage421:$D/stage415:$D/stage90:$D:$SHIM python $D/stage421/whole421.py train 4 $A/bank_n4_192 "$W/unbroken_small256w4_j3_s42" cold 1200 200 $F > "$W/unbroken.log" 2>&1
"$PY" -c "
import torch; a,b=[torch.load(f,map_location='cpu',weights_only=False) for f in ('$A/runs/$RUN/model_01200.pt','$W/unbroken_small256w4_j3_s42/model_01200.pt')]
print('keys', list(a)); print('stopped and continued = unbroken:', all(torch.equal(v, b['model'][k]) for k, v in a['model'].items()))"
echo "ANOTHER SET, its partner missing: $(S421_TAG=other job 42 | last)"
partner other; echo "ANOTHER SET: $(S421_TAG=other job 42 | last)"; ls $A/stage421other/exports
echo "ANOTHER SET without a tag: $(S421_BANK=$A/bank_n4_192other job 42 | last)"
again() { rm -rf $O/DONE_s42 $O/repeat_s42.json $O/repeat; }
again; echo "TOO SLOW for its time: $(S421_LIMIT=$(($(cat $O/seconds_s42) + 700)) job 42 | last)"
sed -i.keep -E 's/^(step +250 global )[0-9.]+/\19.999/' $A/logs/adni_n4_192_$E.log; again; echo "SPOILT partner's loss: $(job 42 | last)"; mv $A/logs/adni_n4_192_$E.log.keep $A/logs/adni_n4_192_$E.log
sed -i.keep 's/"seed": "42"/"seed": "42", "extra": "1"/' $A/runs/adni_n4_192_$E/report.json; echo "SPOILT partner's settings: $(job 42 | last)"; mv $A/runs/adni_n4_192_$E/report.json.keep $A/runs/adni_n4_192_$E/report.json
echo "SPOILT boxes: $(S421_BOXES_SHA=000000000000 job 42 | last)"
echo x >> $D/stage421/NOTES.md; echo "SPOILT rules: $(job 42 | last)"
