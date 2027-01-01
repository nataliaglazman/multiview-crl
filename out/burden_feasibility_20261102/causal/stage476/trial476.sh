#!/bin/bash
# Stage 476's own programs and job scripts on made-up scans of 32 voxels (lab PC).   bash trial476.sh WORK
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$(cd "$S/.." && pwd); ROOT=/home/ng24/projects/multiview-crl D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore
M=$W/checkout; R=$M/$D; mkdir -p "$R"/adni/{logs,runs,stage212,stage384,stage418p/exports,stage418u/{local,reads},stage420/exports,stage476,bank_n4_96} "$W/bin" "$M/out/regional_pilot_20261028"
for x in stage409b:409 stage418u:418/after stage420:420 stage415:415 stage355:355 stage340:340 stage343:343 stage345:345 stage330:330 stage317:317 stage305:305 stage281:281 stage260:260 stage222:222 stage251:251 stage187:187 stage288:288 stage384:384 stage301:301 stage228:228 stage364:364 \
    stage406:406 stage400:400 stage376:376 stage371:371 stage375:375 stage344:344 stage339:339 stage328:328 stage331:331 stage323:323 stage318:318 stage208:208 stage410:410 stage333:333; do
    mkdir -p "$R/${x%%:*}"; cp "$C/stage${x##*:}"/*.{py,sh,json,npz} "$R/${x%%:*}/" 2> /dev/null; done
mkdir -p "$R/stage90" "$R/stage304" "$R/stage476"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"; cp "$ROOT/$D/panel_check.py" "$R/stage90/" 2> /dev/null; cp -r "$C/stage304/quick" "$R/stage304/"
cp "$S"/*.py "$S"/*.sh "$S"/*.json "$S"/RULES.md "$R/stage476/"; cp $ROOT/$D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r "$ROOT/$D/reference" "$R/reference"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
sed -i -e '/^for pair in/,/^done/d' -e '/frozen_u.sha256/d' -e '/shared_local.npz.sha256/d' "$R/stage476/job_check476.sh"; sed -i -e '/^for pair in stage305/,/^done/d' "$R/stage476/job_train476.sh"
(cd "$R/stage476" && sha256sum RULES.md *.py *.sh > frozen.sha256)
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni; export SHIM=out/regional_pilot_20261028/shim:.
python - "$A" <<'EOT'
import hashlib, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
a, rng, e = Path(sys.argv[1]), np.random.default_rng(4), 32
g = np.stack(np.meshgrid(*[np.linspace(-1, 1, e)] * 3, indexing="ij")); brain = (g ** 2).sum(0) < .8
n, k = {"train": 72, "val": 34, "test": 34}, 12
total = sum(n.values()); s = rng.normal(size=(total, k))
common = np.stack([gaussian_filter(rng.normal(size=(e,) * 3), 2) for _ in range(k)]); common /= common.std((1, 2, 3), keepdims=True)
ids, at = np.array([f"made{i:04d}" for i in range(total)]), 0
for split, m in n.items():
    x = np.tensordot(s[at:at + m], common, 1)
    for view, sign in (("t1", 1), ("flair", -1)):
        y = (sign * x + 1.5 * np.stack([gaussian_filter(rng.normal(size=(e,) * 3), .8) * 3 for _ in range(m)]) + 6) * brain
        np.save(a / f"bank_n4_96/{split}_{view}.npy", (y / 6).astype(np.float16))
    np.save(a / f"bank_n4_96/{split}_ids.npy", ids[at:at + m]); at += m
(a / "bank_n4_96/bank_meta.json").write_text("{}")
c = np.arange(e) // 16
np.savez(a / "stage212/parcels212.npz", GEO256=np.where(brain, c[:, None, None] * 4 + c[None, :, None] * 2 + c[None, None, :], -1).astype(np.int16))
np.save(a / "stage384/ids.npy", ids)
rows = np.r_[np.arange(0, 50), np.arange(72, 116)]; held = rows >= 72
y = s[rows] @ rng.normal(size=(k, 253)) + 2 * rng.normal(size=(len(rows), 253))
np.savez(a / "stage418u/local/people.npz", y=y, rows=rows, held=held, seed=0, cov=rng.normal(size=(len(rows), 6)), at=np.arange(len(rows)), n_train=72)
np.savez(a / "stage418u/local/own.npz", own=y - y.mean(1, keepdims=True), size=y[:, :10]); np.save(a / "stage418u/local/wmh.npy", y[:, 0])
x = rng.normal(size=(total, 64)); w = [rng.normal(size=(32, 32)) / 32**.5 for _ in range(2)]
x[:, :12] += 2 * s; x[:, 32:44] += 2 * s
h = hashlib.sha256("\n".join(ids[:72]).encode()).hexdigest()
np.savez(a / "stage418p/targets_local.npz", train=x[:72], rest=x[72:], ids=h, aim="local")
o = [x[:72, v * 32:(v + 1) * 32] @ w[v] for v in range(2)]
np.savez(a / "stage418p/shared_local.npz", ids=h, **{f"w_{v}": w[v] / np.sqrt(o[v].var(0).mean()) for v in range(2)}, **{f"b_{v}": np.zeros(32) for v in range(2)})
EOT
T=200 E=100; export S409_TRAIN=72 S409_PROCS=2 S476_TRIAL=1 S476_STEP=$T
N=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42
PYTHONPATH=$D/stage301:$D/stage333:$D/stage305:$D/stage90:$D:$SHIM python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$N cold $T $E --pool tail --t1key t1 --real --rotate 3 --patch-weight 0 \
    --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches $E --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every $((E / 2)) > $A/logs/$N.log 2>&1
echo "first network: $(tail -n 1 $A/logs/$N.log)"
mkdir -p $A/stage333/{exports,ckpt/${N}_step00200}; K=$A/stage333/ckpt/${N}_step00200; cp $A/runs/$N/report.json $K/; ln -sfn "$(realpath $A/runs/$N)/model_00200.pt" $K/model.pt
PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python $D/stage228/export228.py $A/stage333/exports $K > "$W/export.log" 2>&1 || tail -n 2 "$W/export.log"
python - "$A" "$N" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, n = Path(sys.argv[1]), sys.argv[2]
d = dict(np.load(a / f"stage333/exports/{n}_step00200.npz")); rng = np.random.default_rng(1)
for folder, tag in (("stage418p", "aimlocal418_small256w0_shared_"), ("stage420", "own256w4_"), ("stage418p", "aimlocal418_small256w0_")):
    np.savez(a / folder / "exports" / (n.replace("predict0_", "predict0_" + tag) + "_step00200.npz"), **{k: v + .2 * v.std() * rng.normal(size=v.shape).astype(np.float32) if k.startswith("code_") else v for k, v in d.items()})
EOT
mkdir -p $A/stage476/logs; touch $A/stage476/logs/protocol.done
bash $D/stage476/job_check476.sh > "$W/check.log" 2>&1; cut -c1-300 "$W/check.log"; echo; cut -c1-330 $A/stage476/rule.txt
export S415_STEPS=$T S415_EVERY=$E S415_SAVE=50 S415_REBUILD=$E S415_AT=$T S418_LOOK=$E S418_TASK_EVERY=100 S415_LIMIT=1500 S415_BOXES_SHA=$(sha256sum $A/stage212/parcels212.npz | cut -c1-12)
echo; echo "refused before a word: $(sed -i 's/^TRAIN .*/STOP: nothing is trained/' $A/stage476/rule.txt; bash $D/stage476/job_train476.sh F 42 | tail -n 1 | cut -c21-)"
printf 'TRAIN F\nTRAIN I\n' >> $A/stage476/rule.txt
for k in F I; do bash $D/stage476/job_train476.sh $k 42 > "$W/train_$k.log" 2>&1 & done; wait
for k in F I; do tail -n 2 "$W/train_$k.log" | cut -c1-260; grep -hE "^stage 476|^second task|^parts of small" $A/logs/*aimpairs476${k}*.log | cut -c1-170; mkdir -p $A/stage476/net$k/logs; touch $A/stage476/net$k/logs/protocol.done; done
for k in F I; do bash $D/stage476/job_check476.sh $k > "$W/net_$k.log" 2>&1 & done; wait
for k in F I; do tail -n 2 "$W/net_$k.log" | cut -c1-260; head -4 $A/stage476/net$k/netrule.txt | cut -c1-260; done
echo TRIAL DONE
