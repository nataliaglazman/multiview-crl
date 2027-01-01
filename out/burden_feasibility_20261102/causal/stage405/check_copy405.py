"""Stage 405's trainer copy against stage 313's (gate G1; rules in causal/stage405/RULES.md), on the CPU, on made-up scans (stage 313's check_copy313.py does the work).

  off      --fine-last unused: R1's flags, and P1's flags, leave the same weights to the last bit as stage 313's copy
  on       with --fine-last the last convolution is 64 -> 8 channels, kernel 3, on the fourth's grid, and the linear map takes 8 x cells numbers; the log says so; the networks train (weights move);
           a run stopped at step 4 and continued to 6 equals the run that never stopped, contrastive and autoencoder (decoders included); export405.py rebuilds the network from its report and
           gives finite codes of the right size

  python causal/stage405/check_copy405.py WORKDIR        (from the repo root)
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage313"))
import check_copy313 as K  # noqa: E402

K.COPY["405"] = HERE


def export(work, name):
    """export405.py on a run's last checkpoint; the largest difference between its training codes and the trainer's network applied by hand."""
    run, folder = work / name, work / f"{name}_step6"
    folder.mkdir()
    shutil.copy(run / "report.json", folder / "report.json")
    shutil.copy(run / "model_00006.pt", folder / "model.pt")
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (HERE, K.D / "stage90", K.D, K.ROOT / "out/regional_pilot_20261028/shim", K.ROOT))), CUDA_VISIBLE_DEVICES="", PYTHONWARNINGS="ignore",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, str(HERE / "export405.py"), str(work / "exports"), str(folder)], capture_output=True, text=True, env=env, cwd=K.ROOT)
    if r.returncode:
        raise SystemExit(f"export405.py failed:\n{(r.stdout + r.stderr)[-1500:]}")
    return r.stdout


def main():
    work = Path(sys.argv[1])
    if work.exists():
        shutil.rmtree(work)
    K.bank(work / "bank")
    p1 = K.flags()
    r1 = [f for f in p1 if f not in ("--one-scan-type-at-a-time", "--recon-only")]
    fine = ["--fine-last"]
    runs = {"c313": ("313", r1, [6]), "c405": ("405", r1, [6]), "p313": ("313", p1, [6]), "p405": ("405", p1, [6]),
            "f405": ("405", r1 + fine, [6]), "f405_stopped": ("405", r1 + fine, [4, 6]), "g405": ("405", p1 + fine, [6]), "g405_stopped": ("405", p1 + fine, [4, 6])}
    with ThreadPoolExecutor(4) as pool:
        text = dict(zip(runs, pool.map(lambda k: K.train(runs[k][0], work, k, runs[k][1], runs[k][2]), runs)))
    g = lambda a, b: [K.gap(work / a, work / b, s) for s in (2, 4, 6)]
    same = lambda a, b: max(abs(p - q) for p, q in zip(K.losses(work / a), K.losses(work / b)))
    ok = {}
    for name, a, b in (("off, R1's flags", "c313", "c405"), ("off, P1's flags", "p313", "p405"), ("on, contrastive, stopped and continued", "f405", "f405_stopped"),
                       ("on, autoencoder, stopped and continued", "g405", "g405_stopped")):
        ok[name] = max(g(a, b)) == 0 and same(a, b) == 0
        K.say(f"{name}: {b} against {a}, largest difference in any weight at steps 2, 4, 6: {g(a, b)}; in any logged loss: {same(a, b)} -> {ok[name]}")
    for name in ("f405", "g405"):
        first, last = (torch.load(work / name / f"model_{s:05d}.pt", map_location="cpu")["model"] for s in (2, 6))
        shapes = {k: tuple(v.shape) for k, v in last.items() if k.startswith("encoder.net.") and v.ndim > 1}
        conv, linear = list(shapes.values())[-2:]
        moved = max(float((first[k].double() - last[k].double()).abs().max()) for k in shapes)
        cells = int(K.np.load(work / "bank" / "train_t1.npy", mmap_mode="r").shape[-1]) // 16
        ok[f"{name} shapes"] = conv == (8, 64, 3, 3, 3) and linear == (512, 8 * cells**3) and moved > 0 and f"fine last layer: the map is {cells}^3 cells of 8 channels" in text[name] \
            and "fifth convolution: the map" not in text[name]
        K.say(f"{name}: last convolution {conv}, linear map {linear}, largest move of a weight from step 2 to 6 {moved:.2e} -> {ok[f'{name} shapes']}")
    ok["lines"] = "resumed the decoders too" in text["g405_stopped"] and "fifth convolution: the map" in text["c405"] and "fine last layer" not in text["c405"]
    out = export(work, "f405")
    import numpy as np

    d = np.load(work / "exports" / "f405_step6.npz")
    ok["export"] = d["code_train"].shape == (2, 64, 512) and bool(np.isfinite(d["code_train"]).all()) and "as the finer last layer" in out
    K.say(f"export405.py on f405: codes {d['code_train'].shape}, finite; its first line: {out.strip().splitlines()[0][:120]} -> {ok['export']}")
    K.say(f"contrastive held-out loss at steps 0, 2, 4, 6, 6^3 x 64 (2 mm stand-in: 1^3) and the finer layer: {[round(x['heldout']['heldout_loss'], 4) for x in json.loads((work / 'c405' / 'report.json').read_text())['history']]}"
          f" {[round(x['heldout']['heldout_loss'], 4) for x in json.loads((work / 'f405' / 'report.json').read_text())['history']]}")
    K.say("CHECK COPY 405 " + ("PASSES" if all(ok.values()) else f"FAILS {[k for k, v in ok.items() if not v]}"))
    (HERE / "check_copy405.txt").write_text("\n".join(K.LINES) + "\n")
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
