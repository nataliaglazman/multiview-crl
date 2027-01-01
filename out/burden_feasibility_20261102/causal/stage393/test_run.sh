#!/bin/bash
# sides.py inside the real trainer, end to end, CPU, made-up scans, a few steps.   bash test_run.sh WORK
#   O  stage 330's own launcher     L  sides.py with the left side alone: must equal O in weights and held-out losses
#   U, X  the two arms              C  arm X stopped after its first save and continued: must equal X
set -uo pipefail
P=$(cd "$(dirname "$0")" && pwd) W=$(realpath "$1"); cd /home/ng24/projects/multiview-crl || exit 1
D=out/burden_feasibility_20261102 S=$D/causal PY=/home/ng24/miniconda3/envs/monai_env/bin/python R=$W/runs
rm -rf "$R"; mkdir -p "$R"/{O,L,U,X,C}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$S/stage301:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$P
F="cold 4 2 --pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 32 --code-batches 2 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42"
B="$W/bank_n4_96 $W/bank_n4_192" N=codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42
nice -n 5 $PY $S/stage330/window330.py train F16 g09 "$W/boxes330" $B "$R/O/adni_n4_192_F16_g09_$N" $F > "$R/O.log" 2>&1
nice -n 5 $PY -c "import sys; sys.path.insert(0, '$P'); import sides; a = sys.argv[1:]; sides.train('usual', *a[:3], a[3:], both=False)" "$W/boxes330" "$W/right" $B "$R/L/adni_n4_192_F16_g09_$N" $F > "$R/L.log" 2>&1
arm() { nice -n 5 $PY "$P/sides.py" train "$1" "$W/boxes330" "$W/right" $B "$R/$2/adni_n4_192_F16_g09_sides_$1_$N" $F --resume-every 2; }
arm usual U > "$R/U.log" 2>&1; arm leftright X > "$R/X.log" 2>&1
arm leftright C > "$R/C.log" 2>&1 & until ls "$R"/C/*/resume.pt > /dev/null 2>&1; do sleep .1; jobs -r | grep -q . || break; done; pkill -9 -f "sides.py train leftright .*$R/C/"; wait 2> /dev/null
ls "$R"/C/*/model_00004.pt > /dev/null 2>&1 && echo "C was not stopped in time"
arm leftright C >> "$R/C.log" 2>&1
for a in "usual U" "leftright X"; do set -- $a; $PY "$P/sides.py" export "$W/boxes330" "$W/right" "$R/$1.npz" "$R/$2/adni_n4_192_F16_g09_sides_$1_$N" 4 2>&1 | tail -n 1; done
grep -h "^arm\|^batches\|^resumed\|REFUSED\|Error" "$R"/*.log | cut -c1-330
$PY - "$R" "$W" <<'EOT'
import glob, json, sys, numpy as np, torch
r, w = sys.argv[1:]; one = lambda x, f: glob.glob(f"{r}/{x}/*/{f}")[0]
st = lambda x, k: torch.load(one(x, f"model_{k:05d}.pt"), map_location="cpu")["model"]
same = lambda a, b, k: all(torch.equal(p, q) for p, q in zip(st(a, k).values(), st(b, k).values()))
loss = lambda x: [h["heldout"]["heldout_loss"] for h in json.load(open(one(x, "report.json")))["history"]]
def weights(x):
    found = {k for k in open(f"{r}/{x}.log").read().splitlines() if k.startswith("start weights")}
    return found.pop() if len(found) == 1 else None
ok = {"left side alone = stage 330's trainer, weights at steps 2 and 4": same("O", "L", 2) and same("O", "L", 4), "and held-out losses": loss("O") == loss("L"),
      "stopped and continued = unbroken": same("X", "C", 4) and loss("X") == loss("C"), "both arms start from the same weights": weights("U") == weights("X") != None and weights("U") == weights("C"), "the arms differ": not same("U", "X", 4),
      "three evaluations in each run": len(loss("U")) == 3}
z = np.load(f"{r}/leftright.npz"); ok["export: 2 scans x people x 64, finite"] = z["code_train"].shape == (2, 40, 64) and all(np.isfinite(z[f"code_{s}"]).all() for s in ("train", "val", "test"))
# the export against the network itself, by hand
import warm, sides as S, window330 as W
c = st("X", 4); net = torch.nn.Sequential(*[torch.nn.Identity()]); model = warm.T.build_encoder(warm.run_args()); warm.ae_arm(model, 0, 1, 96, 32); model.load_state_dict(c)
_, m = W.region_mask(16, "g09"); b = W.box_of(m); d = [s.stop - s.start for s in b]; o = [(96 - n) // 2 for n in d]; gap = 0
for v, name, enc in ((0, "t1", model.encoder), (1, "flair", model.encoder_v1)):
    x = np.load(f"{w}/bank_n4_192/test_{name}.npy", mmap_mode="r")[5]
    for side, s in ((0, x), (1, np.roll(x[::-1], -1, 0))):
        q = np.zeros((96,) * 3, np.float32); q[tuple(slice(a, a + n) for a, n in zip(o, d))] = np.where(m, s, 0)[b]
        with torch.no_grad(): y = enc.net(torch.from_numpy(q)[None, None]).numpy().ravel()
        gap = max(gap, np.abs(y - z["code_test"][v, 5, 32 * side : 32 * side + 32]).max() / np.abs(y).max())
ok[f"exported codes = the network run by hand on the flipped scan (gap {gap:.0e})"] = gap < 1e-4
for k, v in ok.items(): print("ok  " if v else "FAIL", k)
print("ALL RUN TESTS PASS" if all(ok.values()) else "SOME FAILED")
EOT
