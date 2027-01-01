"""Stage 443 (rules: causal/stage443/NOTES.md): codes and 8 mm averages of saved 1 mm networks. Nothing is trained.

  python export443.py saved A O BOXES        # codes of the 18 one-match and autoencoder networks of 64, 128 and 256 numbers at step 20,000 (stages 313 and 315), into O/saved; gate E
  python export443.py layer A O BOXES RUN    # one new network: its 8 mm layer averaged in the 256 boxes, into O/layer8; its saved code must come back

Files with one row a person stay on the cluster; the log holds group results only.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from export400 import average
from export406 import check_maps, shares

SPLITS, VIEWS, SEEDS, SIZES = ("train", "val", "test"), ("t1", "flair"), (42, 1, 2), (64, 128, 256)
NAME = "adni_n4_192_codebatch_predict0_c{}_20k_j3_{}5_scanonly_s{}"
KNOWN = {NAME.format(c, k, 2): f"stage{f}/exports" for c in (64, 256) for k, f in (("aeenc", 313), ("aerecon", 315))}  # exist at step 20,000
EIGHT = (NAME.format(512, "aeenc", 42), "stage406/ce42.npz")  # its averages exist
END, CODE_TOL, MAP_TOL, BATCH = int(os.environ.get("S443_STEPS", 20000)), 1e-3, 1e-5, 16
LIMIT = float(os.environ.get("S443_LIMIT", 1800))
t0 = time.time()


def stop(why):
    raise SystemExit(f"STOP: {why}")


def note(text):
    print(f"{text} ({time.time() - t0:.0f} s)", flush=True)


def put(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


def networks(A, run, window, device):
    """The two encoders of a saved run: five halving convolutions and one linear layer."""
    import torch
    from torch import nn

    state = torch.load(A / "runs" / run / f"model_{END:05d}.pt", map_location="cpu", mmap=True)
    if state["step"] != END:
        stop(f"{run} is saved at step {state['step']}")
    out = []
    for start in ("encoder.net.", "encoder_v1.net."):
        w = {k.removeprefix(start): v.clone() for k, v in state["model"].items() if k.startswith(start)}
        layers, last = [], 1
        for wide in (16, 32, 64, 64, 64):
            layers += [nn.Conv3d(last, wide, 4, stride=2, padding=1), nn.GELU()]
            last = wide
        net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * (window // 32) ** 3, w["11.weight"].shape[0]))
        net.load_state_dict(w)
        out.append(net.to(device).eval())
    return out


def far(new, old):
    """Largest distance, of a number's spread over the people."""
    return float((np.abs(new - old) / np.maximum(old.std(1, keepdims=True), 1e-12)).max())


def pull(A, boxes, runs, eight):
    """{run: (codes, averages or None)}, (2 scans, people, numbers), in the bank's order; one pass over the scans for all runs."""
    import torch

    device, bank = "cuda" if torch.cuda.is_available() else "cpu", A / "bank_n4_192"
    ids = {s: np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}
    scans = {(s, v): np.load(bank / f"{s}_{v}.npy", mmap_mode="r") for s in SPLITS for v in VIEWS}
    window = scans["train", "t1"].shape[1]
    if any(x.shape != (len(ids[s]), *(window,) * 3) for (s, _), x in scans.items()):
        stop("the scans have another shape")
    weight = None
    if eight:
        labels = np.load(boxes)["GEO256"].astype(int)
        weight = torch.as_tensor(shares(labels, 8), dtype=torch.float32, device=device)
        off = check_maps(labels, 8, weight, device)
        if not off <= MAP_TOL:
            stop(f"E: the averages are {off:.1e} off on made-up maps")
        note(f"E: averages on made-up maps {off:.1e} off")
    nets, got = {r: networks(A, r, window, device) for r in runs}, {r: ([], []) for r in runs}
    note(f"{len(nets)} networks loaded, on {device}")
    todo = [(s, i) for s in SPLITS for i in range(0, len(ids[s]), BATCH)]
    for v, view in enumerate(VIEWS):
        rows = {r: ([], []) for r in runs}
        with ThreadPoolExecutor(8) as pool, torch.no_grad():
            load = lambda t: np.array(scans[t[0], view][t[1] : t[1] + BATCH])
            ahead = [pool.submit(load, t) for t in todo[:8]]
            for j in range(len(todo)):
                if j + 8 < len(todo):
                    ahead.append(pool.submit(load, todo[j + 8]))
                x, ahead[j] = torch.from_numpy(ahead[j].result()).to(device).float()[:, None], None
                for r in runs:
                    layer = nets[r][v][:6](x)
                    rows[r][0].append(nets[r][v][6:](layer).cpu().numpy())
                    if r in eight:
                        rows[r][1].append(average(layer, weight).flatten(1).cpu().numpy())
                if time.time() - t0 > LIMIT:
                    stop(f"the time limit of {LIMIT:.0f} s is reached")
        for r in runs:
            got[r][0].append(np.concatenate(rows[r][0]))
            if r in eight:
                got[r][1].append(np.concatenate(rows[r][1]))
        note(f"{view} done")
    got = {r: (np.stack(c), np.stack(p) if p else None) for r, (c, p) in got.items()}
    if not all(np.isfinite(x).all() for pair in got.values() for x in pair if x is not None):
        stop("not finite")
    return ids, got


def kept(path, ids):
    with np.load(path) as d:
        if not all(np.array_equal(d[f"ids_{s}"].astype(str), ids[s]) for s in SPLITS):
            stop(f"{path.name} holds other people, or another order")
        return np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)


def saved(A, O, boxes):
    runs = [NAME.format(c, k, s) for k in ("aeenc", "aerecon") for c in SIZES for s in SEEDS]
    ids, got = pull(A, boxes, [*runs, EIGHT[0]], [EIGHT[0]])
    gaps = {r: far(got[r][0], kept(A / f / f"{r}_step{END}.npz", ids)) for r, f in KNOWN.items()}
    with np.load(A / EIGHT[1]) as d:
        gaps |= {"code of stage 406's network": far(got[EIGHT[0]][0], d["code"]), "its 8 mm averages": far(got[EIGHT[0]][1], d["p8"])}
    if not max(gaps.values()) <= CODE_TOL:
        stop(f"E: what was saved does not come back: {gaps}")
    at = np.cumsum([0] + [len(ids[s]) for s in SPLITS])
    for r in runs:
        want = json.loads((A / "runs" / r / "report.json").read_text())["args"]
        if str(want["content_units"]) != str(got[r][0].shape[2]) or f"_c{want['content_units']}_" not in r or f"_s{want['seed']}" != r[r.rindex("_"):]:
            stop(f"{r} is not what its name says")
        put(O / f"saved/{r}_step{END}.npz", **{f"code_{s}": got[r][0][:, at[i] : at[i + 1]] for i, s in enumerate(SPLITS)}, **{f"ids_{s}": ids[s] for s in SPLITS},
            meta=np.array(json.dumps({"run": f"{r}_step{END}", "step": END, "written by": "stage 443"})))
    note("gate E passes: " + "; ".join(f"{k}: {v:.1e}" for k, v in gaps.items()))
    print(f"CODES WRITTEN {len(runs)}", flush=True)


def layer(A, O, boxes, run):
    ids, got = pull(A, boxes, [run], [run])
    code, eight = got[run]
    gap = far(code, kept(O / f"exports/{run}_step{END}.npz", ids))
    if not gap <= CODE_TOL:
        stop(f"the saved code does not come back: {gap:.1e}")
    put(O / f"layer8/{run}_step{END}.npz", p8=eight, step=END)
    note(f"its code comes back within {gap:.1e} of a number's spread")
    print(f"8 MM LAYER KEPT {eight.shape[2]} numbers a scan", flush=True)


if __name__ == "__main__":
    what, A, O, boxes, *rest = sys.argv[1:]
    {"saved": saved, "layer": layer}[what](Path(A), Path(O), Path(boxes), *rest)
