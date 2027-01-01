#!/bin/bash
# Stage 305's check of the launcher (PC, the stand-in bank): with PyTorch's deterministic algorithms,
#   A  stage 301's trainer on a bank masked on disk (stage 300's way),
#   B  region305.py on the whole bank,
#   C  B with its trainer killed after step 20 and continued by run_resumable.sh
# must end in the same weights and evaluations, and B's export must equal stage 228's export of A.
#   bash check305.sh STANDIN_BANK WORK_FOLDER        (about 90 seconds; A, B and C side by side)
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 C=out/burden_feasibility_20261102/causal
BANK=$1 W=$2 PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
H=$C/stage305 MAP=$C/stage305/geo16.npz
N=adni_n4_96_geo16_g06_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42
rm -rf "$W"; mkdir -p "$W"/{A,B,C,aside,expA,expB}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
 --content-units 32 --code-batches 10 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42"
P=$C/stage301:$D:out/regional_pilot_20261028/shim:.
resumable() { PYTHONPATH=$P PY=$PY bash $C/stage301/run_resumable.sh "$W/C.log" "$W/C/$N" "$W/aside" -- $PY $C/stage301/det301.py \
    $H/region305.py train g06 $MAP "$BANK" "$W/C/$N" cold 30 10 $FLAGS --resume-every 7; }
trainer() { for p in $(pgrep -f "region305.py train g06 $MAP $BANK $W/C/"); do case $(ps -o comm= -p "$p") in python*) echo "$p" ;; esac; done; }
PYTHONPATH=$P $PY $C/stage301/det301.py $C/stage301/warm.py "${BANK}_g06" "$W/A/$N" cold 30 10 $FLAGS > "$W/A.log" 2>&1 &
PYTHONPATH=$P $PY $C/stage301/det301.py $H/region305.py train g06 $MAP "$BANK" "$W/B/$N" cold 30 10 $FLAGS > "$W/B.log" 2>&1 &
{
    resumable > "$W/C1.txt" 2>&1 &
    first=$!
    for i in $(seq 900); do [ -e "$W/C/$N/model_00020.pt" ] && break; sleep .1; done
    kill -9 $(trainer); wait $first; echo "first start: exit $?"
    [ -z "$(trainer)" ] && [ -e "$W/C/$N/resume.pt" ] && [ ! -e "$W/C/$N/model_00030.pt" ] && echo "stopped before step 30 with a save"
    resumable > "$W/C2.txt" 2>&1; echo "second start: exit $?"
} > "$W/C.txt" 2>&1 &
wait
E=$C/stage228:$D:out/regional_pilot_20261028/shim:.
PYTHONPATH=$E $PY $C/stage228/export228.py "$W/expA" "$W/A/$N" > "$W/expA.log" 2>&1 &
PYTHONPATH=$E $PY $H/region305.py export g06 $MAP "$W/expB" "$W/B/$N" > "$W/expB.log" 2>&1 &
wait
cat "$W/C.txt"
$PY - "$W" "$N" "$H/region305.py" <<'EOT'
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
a, b = (np.load(f"{w}/exp{x}/{n}.npz") for x in "AB")
for s in ("train", "val", "test"):
    if not np.array_equal(a[f"code_{s}"], b[f"code_{s}"]) or not np.array_equal(a[f"ids_{s}"], b[f"ids_{s}"]): bad.append(f"export {s}")
print("resume line:", resumed[0][:60].strip() if resumed else "none")
print("export", {k: a[k].shape for k in a.files if k.startswith("code")}, "| weights moved by up to", round(moved, 4), "between steps 10 and 30")
print("held-out loss by step", [(r["step"], round(r["heldout"]["heldout_loss"], 4)) for r in history("C")])
sha = hashlib.sha256(open(launcher, "rb").read()).hexdigest()[:12]
print(f"CHECK 305 {'FAILS: ' + '; '.join(bad) if bad else 'PASSES'} region305.py {sha}")
sys.exit(bool(bad))
EOT
