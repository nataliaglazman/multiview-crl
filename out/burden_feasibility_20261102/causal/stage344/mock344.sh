#!/bin/bash
# Stage 344: job_train344.sh on made-up scans in a folder laid out like the cluster's checkout; processor only (the PC's GPU belongs to other work).
#   bash mock344.sh WORK ADNI_WIDTH.py      (the cluster's stage90/adni_width.py)
# The contrastive partner and a small 1 mm autoencoder are trained first; then the job is killed after a save (a pod moved by Run:ai), started
# again and started a third time. Its weights must equal those of an unbroken run by the trainer's own loader. Stage 333's mock333.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
ROOT=$PWD D=out/burden_feasibility_20261102 C=$PWD/out/burden_feasibility_20261102/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python W=$1
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
M=$W/checkout R=$W/checkout/$D
mkdir -p "$R"/{stage344,stage333,stage305,stage301,stage228,stage276,stage313,stage90} "$R"/adni/{runs,logs} "$M/out/regional_pilot_20261028" "$W/bin"
cp "$C"/stage344/{run344.py,job_train344.sh} "$R/stage344/"; cp "$C/stage333/whole333.py" "$R/stage333/"; cp "$C/stage305/region305.py" "$R/stage305/"
cp "$C"/stage301/{warm.py,run_resumable.sh,resume301.py} "$R/stage301/"; cp "$C"/stage228/{warm.py,export228.py} "$R/stage228/"
cp "$C"/stage276/{warm.py,export276.py} "$R/stage276/"; cp "$C/stage313/warm.py" "$R/stage313/"; cp "$2" "$R/stage90/adni_width.py"
cp $D/*.py "$R/"; rm -f "$R/adni_width.py"; cp -r $D/reference "$R/reference"
ln -s "$ROOT/out/regional_pilot_20261028/shim" "$M/out/regional_pilot_20261028/shim"
for p in training models data eval utils; do ln -s "$ROOT/$p" "$M/$p"; done
"$PY" - "$R/adni" <<'EOT'
import json, sys
from pathlib import Path
import numpy as np
for name, edge, cells in (("bank_n4_96", 48, 6), ("bank_n4_192", 64, 8)):  # smooth anatomy shared by both scans, noise of its own
    root, rng = Path(sys.argv[1]) / name, np.random.default_rng(344)
    root.mkdir(parents=True); (root / "bank_meta.json").write_text(json.dumps({"made": "mock344.sh"}))
    number, k = 0, edge // cells
    common = rng.standard_normal((1, cells, cells, cells), dtype=np.float32)  # what all people share, as real brains do: a rebuilder learns it first
    for split, n in (("train", 72), ("val", 34), ("test", 34)):
        shared = (common + 0.5 * rng.standard_normal((n, cells, cells, cells), dtype=np.float32)).repeat(k, 1).repeat(k, 2).repeat(k, 3)
        for view, sign in (("t1", 1), ("flair", -1)):
            np.save(root / f"{split}_{view}.npy", (sign * shared + 0.4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
        np.save(root / f"{split}_ids.npy", np.array([f"made{number + i:04d}" for i in range(n)])); number += n
EOT
# python as the job calls it, but a training runs under deterministic algorithms (stage 301's launcher)
printf '#!/bin/bash\ncase "$1 ${2:-}" in *whole333.py" train") exec %s %s/stage301/det301.py "$@" ;; esac\nexec %s "$@"\n' "$PY" "$C" "$PY" > "$W/bin/python"
chmod +x "$W/bin/python"
export PATH=$W/bin:$PATH S344_STEPS=100 S344_EVERY=50 S344_SAVE=10 S344_REBUILD=20 S344_PAUSE=1 S344_BEST=50 S344_FINE_STEP=4
cd "$M" || exit 1
A=$D/adni O=$D/adni/stage344 E=codebatch_predict0_c512_20k SHIM=out/regional_pilot_20261028/shim:.
S=adni_n4_96_${E}_j1p5_aeenc_scanonly_s42 Q=adni_n4_96_${E}_j1p5_aerecon_scanonly_s42 FINE=adni_n4_192_${E}_j3_aerecon5_scanonly_s42
FLAGS=(--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-neighbours 31
    --keep-checkpoints --backbone ae --cut-residual --seed 42)
TP=$D/stage301:$D/stage305:$D/stage90:$D:$SHIM
PYTHONPATH=$TP python "$D/stage333/whole333.py" train "$A/bank_n4_96" "$A/runs/$S" cold 100 50 "${FLAGS[@]}" --code-batches 20 --jitter 1.5 --resume-every 10 > "$A/logs/$S.log" 2>&1 &
PYTHONPATH=$D/stage313:$D/stage90:$D:$SHIM "$PY" "$D/stage313/warm.py" "$A/bank_n4_192" "$A/runs/$FINE" cold 4 2 "${FLAGS[@]}" --code-batches 2 --jitter 3 --resume --fifth-conv --recon-only \
    --one-scan-type-at-a-time > "$A/logs/$FINE.log" 2>&1 &
wait
echo "partner: $(tail -n 1 "$A/logs/$S.log" | cut -c1-120); 1 mm autoencoder: $(tail -n 1 "$A/logs/$FINE.log" | cut -c1-120)"
setsid bash "$D/stage344/job_train344.sh" 42 >> "$W/job.log" 2>&1 & pid=$!
for i in $(seq 3000); do [ -e "$A/runs/$Q/model_00050.pt" ] && break; kill -0 $pid 2> /dev/null || break; sleep .1; done
kill -9 -- "-$pid"; wait $pid 2> /dev/null
echo "stopped the job; saves: $(ls "$A/runs/$Q/resume.pt" 2> /dev/null | wc -l); done marks: $(ls "$O"/DONE_* 2> /dev/null | wc -l)"
bash "$D/stage344/job_train344.sh" 42 >> "$W/job.log" 2>&1 &
PYTHONPATH=$TP "$PY" "$C/stage301/det301.py" "$D/stage301/warm.py" "$A/bank_n4_96" "$W/unbroken" cold 100 50 "${FLAGS[@]}" --code-batches 20 --jitter 1.5 --recon-only > "$W/unbroken.log" 2>&1 &
wait
cut -c1-330 "$W/job.log"
echo "resume lines $(grep -c '^resumed at step' "$A/logs/$Q.log"); $(grep -aE '^step +(50|100) global' "$A/logs/$Q.log" | tr '\n' ' ')"
before=$(ls -l --time-style=full-iso "$O/exports" | sha256sum); bash "$D/stage344/job_train344.sh" 42 | tail -n 1 | cut -c21-
[ "$before" = "$(ls -l --time-style=full-iso "$O/exports" | sha256sum)" ] && echo "a third start changes nothing"
# a partner with other shifts, and a partner that starts elsewhere, are refused
for change in 's/"jitter": "1.5"/"jitter": "3.0"/' 's/"heldout_loss": [0-9.]*/"heldout_loss": 9.9/'; do
    rm -f "$O/DONE_s42"; cp "$A/runs/$S/report.json" "$W/report.json"; sed -i "$change" "$A/runs/$S/report.json"
    bash "$D/stage344/job_train344.sh" 42 | tail -n 1 | cut -c21-200; [ ! -e "$O/DONE_s42" ] && echo "refused"; cp "$W/report.json" "$A/runs/$S/report.json"
done
"$PY" - "$O" "$A" "$W" "$S" "$Q" "$FINE" <<'EOT'
import glob, json, sys
import numpy as np, torch
o, a, w, s, q, fine = sys.argv[1:]
bad = []
def same(x, y):
    x, y = (torch.load(f, map_location="cpu", weights_only=False) for f in (x, y))
    def walk(p, r):
        if isinstance(p, dict): return p.keys() == r.keys() and all(walk(p[k], r[k]) for k in p)
        if isinstance(p, (list, tuple)): return len(p) == len(r) and all(map(walk, p, r))
        return torch.equal(p, r) if torch.is_tensor(p) else np.array_equal(p, r) if isinstance(p, np.ndarray) else True
    return walk(x, y)
if not same(f"{a}/runs/{q}/model_00100.pt", f"{w}/unbroken/model_00100.pt"): bad.append("Q, stopped and continued, differs from an unbroken run")
if same(f"{a}/runs/{q}/model_00100.pt", f"{a}/runs/{s}/model_00100.pt"): bad.append("Q equals its contrastive partner")
c = json.load(open(f"{o}/curves/s42.json"))
if c["start"][0] != c["start"][1]: bad.append(f"the partners start apart: {c['start']}")
if not c["training"]["last"] < c["training"]["first"]: bad.append(f"the rebuilding loss does not fall: {c['training']}")
names = sorted(x.split("/")[-1] for x in glob.glob(f"{o}/exports/*.npz"))
for f in names:
    d = np.load(f"{o}/exports/{f}"); m = json.loads(str(d["meta"]))
    if d["code_train"].shape != (2, 72, 512) or d["code_test"].shape != (2, 34, 512) or int(f[-9:-4]) != m["step"]: bad.append((f, m))
    print(f, "step", m["step"], "bank", m["bank"].split("/")[-1])
want = {f"{q}_step{k:05d}.npz" for k in {c["stop"], 50, 100}} | {f"{fine}_step00004.npz"}
if set(names) != want: bad.append(("exports", names))
print("curve", c["curve"], "training", c["training"], "start", c["start"])
print("MOCK TRAIN", "FAILS " + str(bad) if bad else "PASSES")
EOT
