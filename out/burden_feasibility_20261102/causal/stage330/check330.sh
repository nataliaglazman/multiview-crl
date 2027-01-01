#!/bin/bash
# Stage 330's check of the launcher (PC, made-up scans): with PyTorch's deterministic algorithms,
#   A  stage 301's trainer, as it is, on windows cut from the scans another way (test_window330.py's) and stored as a bank,
#   B  window330.py on the whole 1 mm bank,
#   C  B with its trainer killed after step 20 and continued by run_resumable.sh
# must end in the same weights and evaluations, and B's exports must equal stage 228's own export of A.
#   ADNI_WIDTH=<folder with the cluster's adni_width.py> bash check330.sh STANDIN_ROOT WORK_FOLDER ARM gPP
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal
ROOT=$1 W=$2 ARM=$3 G=$4 PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
H=$C/stage330 BANK=$ROOT/bank_n4_192 COARSE=$ROOT/bank_n4_96 CUTS=$ROOT/boxes
N=adni_n4_192_${ARM}_${G}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42
rm -rf "$W"; mkdir -p "$W"/{A,B,C,aside,expA,expB,start/$N,disk}
echo 600 > /proc/self/oom_score_adj
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
 --content-units 32 --code-batches 10 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42"
P=$C/stage301:$D:out/regional_pilot_20261028/shim:.
S330_STANDIN=$ROOT PYTHONPATH=$P:$H $PY - "$W/disk" "$ARM" "$G" <<'EOT' || exit 1
import sys
import numpy as np
import test_window330 as T
out, arm, region = sys.argv[1:]
for split in ("train", "val", "test"):
    np.save(f"{out}/{split}_ids.npy", np.load(T.FINE / f"{split}_ids.npy", allow_pickle=True))
    for view in ("t1", "flair"):
        scans = np.load(T.FINE / f"{split}_{view}.npy", mmap_mode="r")
        np.save(f"{out}/{split}_{view}.npy", np.stack([T.another_way(arm, region, s) for s in scans]).astype(np.float16))
EOT
echo "windows stored: $(du -sh "$W/disk" | cut -f1)"
launcher="$PY $C/stage301/det301.py $H/window330.py train $ARM $G $CUTS $COARSE $BANK"
resumable() { PYTHONPATH=$P PY=$PY bash $C/stage301/run_resumable.sh "$W/C.log" "$W/C/$N" "$W/aside" -- $launcher "$W/C/$N" cold 30 10 $FLAGS --resume-every 7; }
trainer() { for p in $(pgrep -f "window330.py train $ARM $G $CUTS $COARSE $BANK $W/C/"); do case $(ps -o comm= -p "$p") in python*) echo "$p" ;; esac; done; }
PYTHONPATH=$P $PY $C/stage301/det301.py $C/stage301/warm.py "$W/disk" "$W/A/$N" cold 30 10 $FLAGS > "$W/A.log" 2>&1 &
PYTHONPATH=$P $launcher "$W/B/$N" cold 30 10 $FLAGS > "$W/B.log" 2>&1 &
[ "${ARM#?}" = 16 ] && wait  # three of the large windows at once are too much for the PC's GPU
{
    resumable > "$W/C1.txt" 2>&1 &
    first=$!
    for i in $(seq 1800); do [ -e "$W/C/$N/model_00020.pt" ] && break; sleep .1; done
    kill -9 $(trainer); wait $first; echo "first start: exit $?"
    [ -z "$(trainer)" ] && [ -e "$W/C/$N/resume.pt" ] && [ ! -e "$W/C/$N/model_00030.pt" ] && echo "stopped before step 30 with a save"
    resumable > "$W/C2.txt" 2>&1; echo "second start: exit $?"
} > "$W/C.txt" 2>&1 &
wait
E=$C/stage228:$ADNI_WIDTH:$D:out/regional_pilot_20261028/shim:.
cp "$W/B/$N/report.json" "$W/start/$N/"  # no model.pt: the untrained network
PYTHONPATH=$E $PY $C/stage228/export228.py "$W/expA" "$W/A/$N" > "$W/expA.log" 2>&1 &
{ PYTHONPATH=$E $PY $H/window330.py export "$ARM" "$G" "$CUTS" "$W/expB" "$W/B/$N" && mkdir -p "$W/exp0" \
    && PYTHONPATH=$E $PY $H/window330.py export "$ARM" "$G" "$CUTS" "$W/exp0" "$W/start/$N"; } > "$W/expB.log" 2>&1 &
wait
cat "$W/C.txt"; grep -h "gate M" "$W/B.log" | cut -c1-200
$PY - "$W" "$N" "$H/window330.py" <<'EOT'
import hashlib, json, sys
import numpy as np, torch
w, n, launcher = sys.argv[1:]
def state(x, f): return torch.load(f"{w}/{x}/{n}/{f}", map_location="cpu", weights_only=False)
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return torch.equal(a, b) if torch.is_tensor(a) else a == b
def history(x): return json.load(open(f"{w}/{x}/{n}/report.json"))["history"]
bad = []
starts = open(f"{w}/C.txt").read()
resumed = [line for line in open(f"{w}/C.log") if line.startswith("resumed at step")]
if "first start: exit 137" not in starts or "stopped before step 30 with a save" not in starts or "second start: exit 0" not in starts:
    bad.append("C was not stopped and continued")
if len(resumed) != 1 or not 0 < int(resumed[0].split()[3]) < 30: bad.append(f"C: {len(resumed)} resume lines")
for x in "BC":
    for f in ("model_00010.pt", "model_00020.pt", "model_00030.pt", "model.pt"):
        a, b = state("A", f), state(x, f)
        if not all(same(a[k], b[k]) for k in ("model", "pool", "step")): bad.append(f"{x}: {f}")
    strip = lambda h: [{k: v for k, v in r.items() if k not in ("seconds", "time", "elapsed")} for r in h]
    if strip(history("A")) != strip(history(x)): bad.append(f"{x}: evaluations")
moved = max(float((state("A", "model_00010.pt")["model"][k].float() - v.float()).abs().max()) for k, v in state("A", "model.pt")["model"].items())
a, b, start = (np.load(f"{w}/{x}/{n}.npz") for x in ("expA", "expB", "exp0"))
for s in ("train", "val", "test"):
    if not np.array_equal(a[f"code_{s}"], b[f"code_{s}"]) or not np.array_equal(a[f"ids_{s}"], b[f"ids_{s}"]): bad.append(f"export {s}")
steps = [json.loads(str(x["meta"]))["step"] for x in (a, b, start)]
if steps != [30, 30, 0] or np.allclose(b["code_val"], start["code_val"]): bad.append(f"export steps {steps}")
weights = {k: sum(v.numel() for v in state("B", "model.pt")[k].values()) for k in ("model", "pool")}
print("resume line:", resumed[0][:60].strip() if resumed else "none")
print("export", {k: a[k].shape for k in a.files if k.startswith("code")}, "| weights moved by up to", round(moved, 4), "between steps 10 and 30 | numbers kept", weights)
print("held-out loss by step", [(r["step"], round(r["heldout"]["heldout_loss"], 4)) for r in history("C")])
sha = hashlib.sha256(open(launcher, "rb").read()).hexdigest()[:12]
print(f"CHECK 330 {n.split('_')[3]} {n.split('_')[4]} {'FAILS: ' + '; '.join(bad) if bad else 'PASSES'} window330.py {sha}")
sys.exit(bool(bad))
EOT
