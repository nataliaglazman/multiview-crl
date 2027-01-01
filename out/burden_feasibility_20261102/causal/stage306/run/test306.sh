#!/bin/bash
# Stage 306, gate P for the trainer, on the PC's CPU (the GPU belongs to other runs), with the cluster's warm.py (69506dc92387) and a small cut of the real bank:
#   copy: train306.py with its new options off = ae_bank.py, 200 steps (every reported loss and every saved tensor)
#   resume: stopped twice with SIGKILL and continued through stage 301's run_resumable.sh = one unbroken run (long schedule, kept copy)
set -uo pipefail
cd /home/ng24/projects/multiview-crl; D=out/burden_feasibility_20261102; S=$D/causal/stage306; T=${T:-/tmp/s306_test}; export PY=$HOME/miniconda3/envs/monai_env/bin/python
mkdir -p $T/env; [ -s $T/env/warm.py ] || ssh -o BatchMode=yes aicheadnode "cat /nfs/home/nglazman/crl-2/multiview-crl/$D/warm.py" > $T/env/warm.py
[ "$(sha256sum $T/env/warm.py | cut -c1-12)" = 69506dc92387 ] || { echo "no copy of the cluster's warm.py"; exit 1; }
ln -sfn $PWD/$D/reference $T/env/reference
export PYTHONPATH=$T/env:$D/causal/stage123:$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
run() { nice -n 10 $PY "$@"; }
case $1 in
bank) $PY - $D/bank_causal_nofield_fixedpos $T/bank <<'PY'
import sys, os, numpy as np
a, b = sys.argv[1:]; os.makedirs(b, exist_ok=True)
for s, n in (("train", 64), ("val", 8)):
    for k in ("t1_04", "flair", "t1_04_res", "flair_res", "vox", "zc", "cells"): np.save(f"{b}/{s}_{k}.npy", np.load(f"{a}/{s}_{k}.npy", mmap_mode="r")[:n])
print("small bank ready")
PY
;;
old) run $D/causal/stage123/ae_bank.py $T/bank $T/old 200 20 --content-units 64 --seed 76 --batch 2 --device cpu > $T/old.log 2>&1; tail -1 $T/old.log;;
new) run $S/run/train306.py $T/bank $T/new 200 20 --content-units 64 --seed 76 --batch 2 --device cpu > $T/new.log 2>&1; tail -1 $T/new.log;;
whole) run $S/run/train306.py $T/bank $T/whole 120 20 --content-units 64 --seed 77 --batch 2 --device cpu --flat 60 --keep 40 --resume-every 10 > $T/whole.log 2>&1; tail -1 $T/whole.log;;
stopped) # the same command, killed after its step-50 and step-90 saves
    # the run folder has the unbroken run's name in another folder, so its recorded arguments differ only in that path
    cmd=(nice -n 10 $PY $S/run/train306.py $T/bank $T/stopped 120 20 --content-units 64 --seed 77 --batch 2 --device cpu --flat 60 --keep 40 --resume-every 10)
    for at in 50 90; do
        setsid bash $D/causal/stage301/run_resumable.sh $T/stopped.log $T/stopped $T/aside -- "${cmd[@]}" > $T/stopped_$at.console 2>&1 & p=$!
        for i in $(seq 1 600); do s=$($PY $D/causal/stage301/resume301.py step $T/stopped 2>/dev/null || echo 0); [ "$s" -ge $at ] && break; sleep 0.5; done
        kill -9 -- -$p; wait $p 2>/dev/null; echo "killed after the save at step $s"
    done
    bash $D/causal/stage301/run_resumable.sh $T/stopped.log $T/stopped $T/aside -- "${cmd[@]}"; tail -1 $T/stopped.log; ls $T/aside 2>/dev/null;;
compare) $PY - $T <<'PY'
import sys, json, torch
T = sys.argv[1]
def same(a, b, f):
    x, y = (torch.load(f"{T}/{r}/{f}model.pt", map_location="cpu") for r in (a, b)); n = 0; assert x["step"] == y["step"]
    for part in ("model", "pool", "decoders"):
        assert x[part].keys() == y[part].keys()
        for k in x[part]: assert torch.equal(x[part][k], y[part][k]), (part, k); n += 1
    h = [json.load(open(f"{T}/{r}/{f}report.json"))["history"] for r in (a, b)]; assert h[0] == h[1] and h[0]; return f"{n} tensors and {len(h[0])} evaluations equal at step {x['step']}"
print("copy (ae_bank.py against train306.py, options off):", same("old", "new", ""))
print("resume (unbroken against stopped twice):", same("whole", "stopped", ""), "; kept copy:", same("whole", "stopped", "step_40/"))
r = open(f"{T}/stopped.log").read(); print("resumed at steps:", [l.split()[-1] for l in r.splitlines() if l.startswith("resumed at step")])
import os; print("resume.pt removed at the end:", not os.path.exists(f"{T}/stopped/resume.pt"))
sys.path.insert(0, "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage306/run"); import train306 as N
assert N.rate(1, 1e-4, None, 60000) == N.rate(30000, 1e-4, 30000, 60000) == N.rate(30001, 1e-4, 30000, 60000) == 1e-4 and abs(N.rate(45001, 1e-4, 30000, 60000) - 5e-5) < 1e-18 and 0 < N.rate(60000, 1e-4, 30000, 60000) < 4e-9; print("learning rate: flat to 30,000, half at 45,000, about zero at 60,000")
PY
;;
esac
