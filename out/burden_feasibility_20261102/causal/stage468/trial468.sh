#!/bin/bash
# The training job itself on made-up scans (32 voxels, processor only).   bash trial468.sh WORK (a new folder)
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=$S/..; ROOT=$(cd "$S/../../../.." && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }
D=out/burden_feasibility_20261102 PY=/home/ng24/miniconda3/envs/monai_env/bin/python; cd "$ROOT" || exit 1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
M=$W/checkout; R=$M/$D; mkdir -p "$R"/{stage468,stage333,stage305,stage301,stage228,stage90,stage420,stage384,adni/logs,adni/runs,adni/stage384,adni/stage420/style} "$W/bin" "$M/out/regional_pilot_20261028"
cp "$S"/{NOTES.md,warm.py,local468.py,whole468.py,after468.py,job_train468.sh} "$R/stage468/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"; cp "$C/stage420/style420.py" "$R/stage420/"; cp "$C/stage384/export384.py" "$R/stage384/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"; cp /data/natalia/stage415_trial/in/adni_width.py "$R/stage90/"
for f in "$D"/*.py; do [[ $f == */adni_width.py ]] || cp "$f" "$R/"; done; cp -r $D/reference "$R/reference"; ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
printf '#!/bin/bash\nexport OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3\ncase "$1 ${2:-}" in *whole[34][36][38].py" train") exec %s %s/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$W/bin" "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"; cp "$C/stage301/det301.py" "$W/bin/"; export PATH=$W/bin:$PATH
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage468 SHIM=out/regional_pilot_20261028/shim:.
python - "$A" <<'EOT'
import sys
from pathlib import Path
import numpy as np
a, rng, n0, ids = Path(sys.argv[1]), np.random.default_rng(4), 0, []
b = a / "bank_n4_96"; b.mkdir(); (b / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        own = rng.standard_normal((n, 2, 2, 2), dtype=np.float32).repeat(16, 1).repeat(16, 2).repeat(16, 3)
        np.save(b / f"{split}_{view}.npy", (sign * shared + own + .3 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    ids.append(np.array([f"made{n0 + i:04d}" for i in range(n)])); np.save(b / f"{split}_ids.npy", ids[-1]); n0 += n
np.save(a / "stage384/ids.npy", np.concatenate(ids))
moved = np.empty((2, n0, 6))
for v in range(2):
    g, at = np.random.default_rng([420, v]), 0
    for size in map(len, ids):
        for i in range(0, size, 32):
            k = min(32, size - i); moved[v, at:at + k] = np.hstack([g.uniform(-3, 3, (k, 3)), g.uniform(-1.5, 1.5, (k, 3))]); at += k
np.savez(a / "stage420/style/truth.npz", moved=moved, curve=np.random.default_rng([420, 9]).uniform(-.3, .3, (2, n0)))
EOT
N=adni_n4_96_codebatch_predict0_ E=c512_20k_j1p5_aeenc_scanonly_s42
F="--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5 --resume-every 50"
REST=$D/stage333:$D/stage305:$D/stage90:$D:$SHIM
echo "== the partner, with stage 301's trainer; then with this stage's copy and its options off (contrastive and autoencoder)"
PYTHONPATH=$D/stage301:$REST python $D/stage333/whole333.py train $A/bank_n4_96 $A/runs/$N$E cold 100 10 $F > $A/logs/$N$E.log 2>&1; tail -n 1 $A/logs/$N$E.log
sed "s/74919e5963e4/$(sha256sum $D/stage468/warm.py | cut -c1-12)/" $D/stage333/whole333.py > ../bin/whole333.py
for k in enc recon; do x=; [ $k = recon ] && x=--recon-only
    [ $k = enc ] || PYTHONPATH=$D/stage301:$REST python $D/stage333/whole333.py train $A/bank_n4_96 $W/old_j1p5_$k cold 100 10 $F $x > $W/old_$k.log 2>&1
    PYTHONPATH=$D/stage468:$REST python $W/bin/whole333.py train $A/bank_n4_96 $W/new_j1p5_$k cold 100 10 $F $x > $W/new_$k.log 2>&1; tail -n 1 $W/new_$k.log; done
PYTHONPATH=$D/stage468:$REST python - "$A/runs/$N$E" $W/new_j1p5_enc $W/old_j1p5_recon $W/new_j1p5_recon <<'EOT'
import json, sys, torch
def flat(d, p=""):
    for k, v in d.items():
        yield from flat(v, p + k + ".") if isinstance(v, dict) else [(p + k, v)]
for a, b in (sys.argv[1:3], sys.argv[3:5]):
    x, y = (dict(flat(torch.load(f"{f}/model.pt", map_location="cpu"))) for f in (a, b))
    assert set(x) == set(y)
    far = max(float((x[k].double() - y[k].double()).abs().max()) for k in x if torch.is_tensor(x[k]) and x[k].numel())
    h = [json.load(open(f"{f}/report.json"))["history"] for f in (a, b)]
    print("OPTIONS OFF: largest difference of a weight", far, "; same report:", h[0] == h[1])
EOT
export S468_LIMIT=3000 S468_STEPS=100 S468_EVERY=10 S468_SAVE=50 S468_REBUILD=50
job() { bash $D/stage468/job_train468.sh "$@" 2>&1; }
echo "== the jobs"; for a in S R; do job $a | cut -c1-600; done
echo "== a second start"; job S
K=$A/runs/${N}style468_$E; mv $K $W/whole_S; mv $O $W/O1
echo "== killed after a save, started again"
setsid bash $D/stage468/job_train468.sh S > $W/kill.log 2>&1 & p=$!
until [ -e $K/resume.pt ]; do sleep .2; done; sleep 1; kill -9 -- -$p $(pgrep -f "$W/bin/det301.py|$M.*whole468" ) 2> /dev/null; pkill -9 -s $p; sleep 1
job S | cut -c1-200; python - $W/whole_S $K <<'EOT'
import sys, torch
x, y = (torch.load(f"{f}/model.pt", map_location="cpu") for f in sys.argv[1:3])
print("RESUMED: largest difference", max(float((x[p][k].double() - y[p][k].double()).abs().max()) for p in ("model", "style") for k in x[p]))
EOT
echo "== refusals"
rm $O/DONE_S; mv $K $W/again_S; echo 0 > $O/seconds_S; S468_LIMIT=8 job S | tail -n 1; ps -eo args | grep -q "[w]hole468.py train S.*$D" && echo "NOT AS IT SHOULD BE: the trainer is still there"
echo x >> $D/stage468/NOTES.md; job R | tail -n 1
echo TRIAL ENDED
