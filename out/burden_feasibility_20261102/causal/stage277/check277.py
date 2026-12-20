"""Stage 277's gate C (rules in causal/stage277/NOTES.md): a smoke run with E8's flags on the main bank, then the
bundle checked against the network. Nothing it prints is read as a result.

    python causal/stage277/check277.py > causal/stage277/check277.txt

From the repo root. The trainer (stage 267's copy, unchanged) runs in a child process with cut_residual_channel wrapped
so that the start's weights are saved; train277.sh's flags are read from the script itself. Checks: one input channel
per view and a 4,096 -> 8 linear map; both views' networks move; a code-batch rebuild and the step-50 loss line in the
log; the checkpoint saved at the last step; bundle277.py's codes finite, 8 wide and equal to the trained encoders'
outputs on the clean test scans, the test subjects in the bank's order; its --untrained network equal to the saved
start; its pool export's training codes equal to the encoders' outputs on the first training subjects.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
TRAINER = D / "causal" / "stage267"
sys.path[:0] = [str(TRAINER), str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
import torch  # noqa: E402

import bank as B  # noqa: E402
import bundle277  # noqa: E402
import warm  # noqa: E402

OUT = S / "smoke"
STEPS, EVERY = 100, 50
PY = sys.executable
RUNNER = """
import os, sys, torch
import warm
original = warm.cut_residual_channel
def cut(model):
    original(model)
    torch.save({k: v.clone() for k, v in model.state_dict().items()}, os.environ["CHECK_START"])
warm.cut_residual_channel = cut
sys.argv = [warm.__file__] + sys.argv[1:]
warm.main()
"""


def flags():
    text = (S / "train277.sh").read_text()
    block = re.search(r"^FLAGS=\((.*?)\)$", text, flags=re.M | re.S)[1]
    return block.split()


def env():
    path = [str(TRAINER), str(D), str(ROOT / "out/regional_pilot_20261028/shim"), str(ROOT)]
    return dict(os.environ, PYTHONPATH=":".join(path), OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
                OPENBLAS_NUM_THREADS="3", PYTHONUNBUFFERED="1")


def main():
    results = {}
    bundle277.check_trainer()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    run, start = OUT / "run", OUT / "start.pt"
    (OUT / "runner.py").write_text(RUNNER)
    bank = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"
    cmd = [PY, str(OUT / "runner.py"), bank, str(run.relative_to(ROOT)), "cold", str(STEPS), str(EVERY)] + flags() + [
        "--content-units", "8", "--seed", "6"]
    print("trainer:", warm.__file__, "flags:", " ".join(cmd[3:]))
    t0 = time.time()
    with open(OUT / "run.log", "w") as log:
        done = subprocess.run(cmd, cwd=ROOT, env=dict(env(), CHECK_START=str(start)), stdout=log, stderr=subprocess.STDOUT)
    seconds = time.time() - t0
    text = (OUT / "run.log").read_text()
    print(f"smoke run: exit {done.returncode}, {seconds:.0f} s for {STEPS} steps with evaluations at 0, 50, 100")
    results["trained"] = done.returncode == 0 and text.rstrip().endswith("DONE")
    results["rebuild_logged"] = "code neighbourhoods rebuilt" in text
    loss50 = re.search(r"^step\s+50 global ([\d.]+)", text, flags=re.M)
    results["loss_line_50"] = loss50 is not None
    timing = re.findall(r"([\d.]+)s/step", text)
    print("log lines:", [line for line in text.splitlines() if line.startswith(("input", "backbone", "step    50"))])
    print("training s/step (last logged):", timing[-1] if timing else None)

    device = warm.pick_device()
    report, model, pool, residual, step = bundle277.load(run, device, trained=True)
    first = model.encoder.net[0]
    linear = model.encoder.net[-1]
    results["one_channel"] = first.in_channels == 1 and model.encoder_v1.net[0].in_channels == 1 and not residual
    results["linear_4096_to_8"] = (linear.in_features, linear.out_features) == (4096, 8)
    results["checkpoint_step"] = step == STEPS
    begin = torch.load(start, map_location="cpu")
    trained = {k: v.cpu() for k, v in model.state_dict().items()}
    moved = {}
    for view in ("encoder.", "encoder_v1."):
        keys = [k for k in begin if k.startswith(view)]
        moved[view] = bool(keys) and all(not torch.equal(begin[k], trained[k]) for k in keys if k.endswith("weight"))
    results["both_views_move"] = all(moved.values())
    print("start keys:", len(begin), "moved per view:", moved)

    subprocess.run([PY, str(S / "bundle277.py"), str(run), str(OUT / "bundle.npz"), "--pool", str(OUT / "pool.npz")],
                   cwd=ROOT, env=env(), check=True)
    subprocess.run([PY, str(S / "bundle277.py"), str(run), str(OUT / "floor.npz"), "--untrained"], cwd=ROOT, env=env(),
                   check=True)
    b = np.load(OUT / "bundle.npz", allow_pickle=True)
    test = warm.Bank(report["args"]["bank"], "test", "t1_04", 1000, False)
    train = warm.Bank(report["args"]["bank"], "train", "t1_04", 1000, False)

    @torch.no_grad()
    def direct(net_model, data):
        out = [[], []]
        for s in range(0, len(data), 50):
            x = data.images(np.arange(s, min(s + 50, len(data))), device)
            t1, flair = x.chunk(2)
            out[0].append(net_model.encoder(t1).flatten(1).cpu().numpy())
            out[1].append(net_model.encoder_v1(flair).flatten(1).cpu().numpy())
        return [np.concatenate(o) for o in out]

    codes = direct(model, test)
    gap = max(float(np.abs(b[f"emb_view{v + 1}"] - codes[v]).max()) for v in range(2))
    results["bundle_equals_encoders"] = gap < 1e-4
    results["bundle_finite_8_wide"] = all(
        np.isfinite(b[k]).all() and b[k].shape == (1000, 8) for k in ("emb_view1", "emb_view2"))
    results["test_order"] = bool(np.allclose(b["z_content"], test.zc[:, list(B.CAUSAL_FACTORS)], atol=1e-6))
    pool_file = np.load(OUT / "pool.npz", allow_pickle=True)
    seen = direct(model, train)
    pool_gap = max(float(np.abs(pool_file["code_train"][v] - seen[v]).max()) for v in range(2))
    results["pool_train_equals_encoders"] = pool_gap < 1e-4 and pool_file["code_train"].shape == (2, 1000, 8)
    print(f"bundle vs encoders max |difference| {gap:.2e}; pool training codes {pool_gap:.2e}")

    _, floor_model, _, _, _ = bundle277.load(run, device, trained=False)
    floor_state = {k: v.cpu() for k, v in floor_model.state_dict().items()}
    keys = [k for k in begin if k.startswith(("encoder.", "encoder_v1."))]
    results["untrained_equals_start"] = bool(keys) and all(torch.equal(begin[k], floor_state[k]) for k in keys)
    f = np.load(OUT / "floor.npz", allow_pickle=True)
    floor_codes = direct(floor_model, test)
    floor_gap = max(float(np.abs(f[f"emb_view{v + 1}"] - floor_codes[v]).max()) for v in range(2))
    results["floor_bundle_equals_start"] = floor_gap < 1e-4
    print(f"untrained bundle vs start network max |difference| {floor_gap:.2e}")

    for k, v in results.items():
        print(f"  {k}: {'pass' if v else 'FAIL'}")
    ok = all(results.values())
    print("CHECK 277 PASSES" if ok else "CHECK 277 FAILS")
    (OUT / "check.json").write_text(json.dumps({"results": results, "seconds": seconds}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
