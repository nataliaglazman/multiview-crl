#!/bin/bash
# Stage 368's checks 1 and 2 (PC, made-up scans, PyTorch's deterministic algorithms, 30 steps on region g09):
#   O  stage 330's launcher and trainer as they are        N  this stage's launcher on stage 276's trainer, no extra people
#   A  stage 276's trainer as it is, with extra people, on windows stored beforehand by other code
#   B  this stage's launcher with extra people, regions cut on the fly        C  B killed after its first save and continued
# O = N and A = B = C in weights, evaluations and exported codes; N and B must differ (the extra people are really used).
#   ADNI_WIDTH=<folder with the cluster's adni_width.py> bash check368.sh ROOT WORK
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 1
D=out/burden_feasibility_20261102 S=$D/causal ROOT=$1 W=$2 PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python} G=g09
H=$S/stage368
N=adni_n4_192_F16_${G}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42 X=adni_n4_192_F16_${G}_codebatch_predict0_c32_48k_j3_aeenc_scanonly_amigo_s42
rm -rf "$W"; mkdir -p "$W"/{O,N,A,B,C}
echo 600 > /proc/self/oom_score_adj
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
SHIM=out/regional_pilot_20261028/shim:.
FLAGS="--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0
 --content-units 32 --code-batches 10 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42"
DET="$PY $H/det301.py"  # a copy of stage 301's: its own folder holds another warm.py, which would come first
sums() { PYTHONPATH=$S/stage276:$D:$SHIM $PY -c "import sys, warm
print(warm.extra_digest(sys.argv[1], 't1', False)[1], warm.extra_digest(sys.argv[2], 't1', False)[1], warm.kept_rows(sys.argv[3], 40)[1])" "$ROOT/extra/bank_n4_192" "$ROOT/extra/bank_n4_96" "$ROOT/keep.npy" 2> /dev/null | tail -n 1; }
read -r x1 x2 k <<< "$(sums)"
rm -rf "$ROOT/boxes368"
PYTHONPATH=$S/stage276:$D:$SHIM $PY $H/window368.py cut "$ROOT/boxes368" "$ROOT/extra/bank_n4_192" "$ROOT/extra/bank_n4_96" "$ROOT/keep.npy" "$x1" "$x2" "$k" > "$W/cut.log" 2>&1; tail -n 1 "$W/cut.log"
new() { PYTHONPATH=$S/stage276:$D:$SHIM $DET $H/window368.py train $G "$ROOT/boxes330" "$ROOT/boxes368" "$ROOT/bank_n4_96" "$ROOT/extra/bank_n4_96" "$ROOT/bank_n4_192" "$@"; }
EX="--extra-bank $ROOT/extra/bank_n4_192 --extra-keep $ROOT/keep.npy"
PYTHONPATH=$S/stage301:$D:$SHIM $DET $S/stage330/window330.py train F16 $G "$ROOT/boxes330" "$ROOT/bank_n4_96" "$ROOT/bank_n4_192" "$W/O/$N" cold 30 10 $FLAGS > "$W/O.log" 2>&1
new "$W/N/$N" cold 30 10 $FLAGS --resume > "$W/N.log" 2>&1
PYTHONPATH=$S/stage276:$D:$SHIM $DET $S/stage276/warm.py "$ROOT/stored" "$W/A/$X" cold 30 10 $FLAGS --extra-bank "$ROOT/stored_extra" --extra-keep "$ROOT/keep.npy" --resume > "$W/A.log" 2>&1
new "$W/B/$X" cold 30 10 $FLAGS $EX --resume > "$W/B.log" 2>&1
new "$W/C/$X" cold 30 10 $FLAGS $EX --resume > "$W/C.log" 2>&1 &
while [ ! "$W/C/$X/resume.pt" -nt "$W/C/$X/model_00010.pt" ] || [ ! -e "$W/C/$X/model_00010.pt" ]; do sleep .02; jobs -r | grep -q . || break; done
pkill -9 -f "window368.py train .*$W/C/"; wait 2> /dev/null
[ -e "$W/C/$X/model_00030.pt" ] && echo "C was not stopped in time"
new "$W/C/$X" cold 30 10 $FLAGS $EX --resume >> "$W/C.log" 2>&1
for x in O N A B C; do
    r=$N; case $x in A | B | C) r=$X ;; esac
    E=$S/stage228:$ADNI_WIDTH:$D:$SHIM
    if [ $x = A ]; then PYTHONPATH=$E $PY $S/stage228/export228.py "$W/exp$x" "$W/$x/$r"; else PYTHONPATH=$E $PY $S/stage330/window330.py export F16 $G "$ROOT/boxes330" "$W/exp$x" "$W/$x/$r"; fi > "$W/exp$x.log" 2>&1
done
# refusals: a changed cut file, a run whose name does not say it has extra people
cp -r "$ROOT/boxes368" "$W/bad"; printf x >> "$W/bad/AMIGO_GEO16_${G}_train_t1.npy"
PYTHONPATH=$S/stage276:$D:$SHIM $PY $H/window368.py train $G "$ROOT/boxes330" "$W/bad" "$ROOT/bank_n4_96" "$ROOT/extra/bank_n4_96" "$ROOT/bank_n4_192" "$W/R1_$X" cold 30 10 $FLAGS $EX 2>&1 | tail -n 1
new "$W/N/x_F16_${G}_y" cold 30 10 $FLAGS $EX 2>&1 | tail -n 1; rm -rf "$W/bad"
grep -h "gate M" "$W"/{N,B}.log; grep -h "^extra bank" "$W/B.log" | sed 's/ from [^ ]*//g'; grep -h "GPU memory" "$W/B.log"; grep -h "resumed after" "$W/C.log" | cut -c1-60
$PY - "$W" "$N" "$X" $H/window368.py <<'EOT'
import hashlib, json, sys
import numpy as np, torch
w, n, x, launcher = sys.argv[1:]
name = {"O": n, "N": n, "A": x, "B": x, "C": x}
state = lambda r, f: torch.load(f"{w}/{r}/{name[r]}/{f}", map_location="cpu", weights_only=False)
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return torch.equal(a, b) if torch.is_tensor(a) else a == b
def history(r): return [{k: v for k, v in h.items() if k not in ("seconds", "time", "elapsed")} for h in json.load(open(f"{w}/{r}/{name[r]}/report.json"))["history"]]
code = {r: np.load(f"{w}/exp{r}/{name[r]}.npz") for r in name}
bad = []
for a, b in (("O", "N"), ("A", "B"), ("A", "C")):
    for f in ("model_00010.pt", "model_00020.pt", "model_00030.pt", "model.pt"):
        p, q = state(a, f), state(b, f)
        if not all(same(p[k], q[k]) for k in ("model", "pool", "step")): bad.append(f"{a} and {b}: {f}")
    if history(a) != history(b): bad.append(f"{a} and {b}: evaluations")
    for s in ("train", "val", "test"):
        if not np.array_equal(code[a][f"code_{s}"], code[b][f"code_{s}"]): bad.append(f"{a} and {b}: codes of {s}")
if same(state("N", "model.pt")["model"], state("B", "model.pt")["model"]): bad.append("the extra people change nothing")
import re
resumed = re.findall(r"^resumed after step (\d+)", open(f"{w}/C.log").read(), re.M)
if len(resumed) != 1 or resumed[0] not in ("10", "20"): bad.append(f"C was not stopped and continued: {resumed}")
print("held-out loss by step, without and with the extra people:", *[[round(h["heldout"]["heldout_loss"], 4) for h in history(r)] for r in "NB"])
print(f"CHECK 368 {'FAILS: ' + '; '.join(bad) if bad else 'PASSES'} window368.py {hashlib.sha256(open(launcher, 'rb').read()).hexdigest()[:12]}")
EOT
