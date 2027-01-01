"""Stage 341, step 2 D: the first runs of a finished training call go on alone, for much longer.

    python long341.py match_disc02 --runs 5 --steps 600000 --out <folder> [--device cuda]
"""
import argparse
from pathlib import Path

import numpy  # noqa: F401  (before torch: step2_341.py hands down MKL_THREADING_LAYER=INTEL, which numpy refuses after torch)
import torch

import run341 as R
import train341 as A
from train341 import T

READS = (*T.READS, *range(325000, 600001, 25000))


def first_runs(state, n):
    """The saved state of runs side by side, cut to the first n. Every weight and every average of AdamW has two networks a run as its first axis."""
    whole = len(state["what"]["seeds"])
    part = lambda t: t[:2 * n].clone() if torch.is_tensor(t) and t.dim() and t.shape[0] == 2 * whole else t
    opt = state["optimizer"]
    return dict(state, what=dict(state["what"], seeds=state["what"]["seeds"][:n]), net={k: part(v) for k, v in state["net"].items()},
                optimizer=dict(opt, state={i: {k: part(v) for k, v in s.items()} for i, s in opt["state"].items()}),
                reads={k: v[:n] for k, v in state["reads"].items()}, losses=[v[:n] for v in state["losses"]])


def go_on(source, out, runs, steps, device):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "state.pt").exists():
        cut = first_runs(torch.load(source / "state.pt", map_location="cpu", weights_only=False), runs)
        T.replace(out / "state.pt", lambda f: torch.save(cut, f))
    what = torch.load(out / "state.pt", map_location="cpu", weights_only=False)["what"]
    T.READS = READS
    if what["goal"] == "rebuild":
        A.train(what["set"], what["seeds"], steps, out, device)
    else:
        T.train(what["set"], what["goal"], what["batches"], what["seeds"], steps, out, device=device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--steps", type=int, default=600_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    go_on(R.RUNS / a.source, a.out, a.runs, a.steps, a.device)
