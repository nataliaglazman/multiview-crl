"""Stage 468 (rules: NOTES.md), right after a training, on the same card: codes of unmoved and of changed scans (stage 420's changes, the same random numbers), and the rebuilding error of
people the network has not seen when content or style is exchanged.   python after468.py ARM RUN EXPORT.npz ADNI OUT
Writes OUT/style/{ARM}42.npz (content), OUT/style/{ARM}42s.npz (style; S only), OUT/errors_{ARM}.npz. One row a person: these stay on the cluster. Prints group numbers only.
"""
import os
import sys
from pathlib import Path

import numpy as np

SPLITS, VIEWS, SHIFT, TURN, POWER, BATCH, UNITS, DONORS = ("train", "val", "test"), ("t1", "flair"), 1.5, 3.0, .3, 32, 512, 3
CODE_TOL = 1e-3


def put(path, **arrays):
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


def each(rebuilt, x):
    """The trainer's recon_loss, one number a scan."""
    weight = (x != 0).to(x.dtype) + 0.1
    return ((rebuilt - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)


def main(arm, run, export, adni, out):
    import torch
    from style420 import curve

    import warm

    run, adni, out, device = Path(run), Path(adni), Path(out), "cuda" if torch.cuda.is_available() else "cpu"
    ids = [np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    sizes, n = [len(x) for x in ids], sum(map(len, ids))
    if not np.array_equal(np.load(adni / "stage384/ids.npy").astype(str), np.concatenate(ids)):
        sys.exit("other people than stage 384's, or another order")
    state = torch.load(run / "model.pt", map_location="cpu")
    edge = np.load(adni / "bank_n4_96/train_t1.npy", mmap_mode="r").shape[-1]
    nets, decoders, heads = [], [], []
    for v, part in enumerate(("encoder.", "encoder_v1.")):
        net = warm.FlatEncoder(1, edge, UNITS)
        net.load_state_dict({k.removeprefix(part): x for k, x in state["model"].items() if k.startswith(part)})
        width = 0
        if arm == "S":
            w = state["style"][f"heads.{v}.weight"]
            head, width = torch.nn.Linear(w.shape[1], w.shape[0]), w.shape[0]
            head.load_state_dict({k: state["style"][f"heads.{v}.{k}"] for k in ("weight", "bias")})
            heads.append(head.to(device).eval())
        dec = warm.ReconDecoder(UNITS + width, edge)
        dec.load_state_dict({k.removeprefix(f"{v}."): x for k, x in state["recon"]["decoders"].items() if k.startswith(f"{v}.")})
        nets.append(net.to(device).eval())
        decoders.append(dec.to(device).eval())
    kinds = ("clean", "moved", "curve")
    code = {c: np.empty((2, n, UNITS), np.float32) for c in kinds}
    style = {c: np.empty((2, n, 32), np.float32) for c in kinds} if arm == "S" else None
    truth = {"moved": np.empty((2, n, 6)), "curve": np.random.default_rng([420, 9]).uniform(-POWER, POWER, (2, n))}
    with torch.no_grad():
        for v, view in enumerate(VIEWS):
            rng, twin = (np.random.default_rng([420, v]) for _ in range(2))
            for j, (split, size) in enumerate(zip(SPLITS, sizes)):
                bank = np.load(adni / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")
                for i in range(0, size, BATCH):
                    x = torch.from_numpy(np.array(bank[i : i + BATCH])).to(device).float()[:, None]
                    here = slice(sum(sizes[:j]) + i, sum(sizes[:j]) + i + len(x))
                    truth["moved"][v, here] = np.hstack([twin.uniform(-TURN, TURN, (len(x), 3)), twin.uniform(-SHIFT, SHIFT, (len(x), 3))])
                    scans = {"clean": x, "moved": warm.jitter(x, SHIFT, TURN, rng), "curve": curve(x, np.exp(truth["curve"][v, here]))}
                    for c, y in scans.items():
                        flat = nets[v].net[:-1](y)
                        code[c][v, here] = nets[v].net[-1](flat).cpu().numpy()
                        if style is not None:
                            style[c][v, here] = heads[v](flat).cpu().numpy()
        with np.load(adni / "stage420/style/truth.npz") as d:
            if not all(np.array_equal(d[k], truth[k]) for k in truth):
                sys.exit("the changes are not stage 420's")
        with np.load(export) as d:
            saved = np.concatenate([d[f"code_{q}"] for q in SPLITS], axis=1)
        far = float((np.abs(code["clean"] - saved) / np.maximum(saved.std(1, keepdims=True), 1e-12)).max())
        if not far <= CODE_TOL or not all(np.isfinite(x).all() for x in (*code.values(), *(style or {}).values())):
            sys.exit(f"the codes are not the exported ones ({far:.1e}), or not finite")
        # people whom the network has not seen; three other people each
        new, count = np.arange(sizes[0], n), n - sizes[0]
        order = np.random.default_rng(468).permutation(count)
        donors = np.empty((DONORS, count), int)
        for k in range(DONORS):
            donors[k, order] = order[(np.arange(count) + 1 + k * (count // 4)) % count]
        if (donors == np.arange(count)).any():
            sys.exit("a person is their own donor")
        c, s = code["clean"][:, new], None if style is None else style["clean"][:, new]
        mean = None if style is None else style["clean"][:, : sizes[0]].mean(1)
        tries = {"own": [(0, None, None)], "content of another person": [(0, k, None) for k in range(DONORS)]}
        if style is not None:
            tries |= {"style of another person": [(0, None, k) for k in range(DONORS)], "content of the other scan": [(1, None, None)], "average style": [(0, None, "mean")],
                      "both of another person": [(0, k, k) for k in range(DONORS)]}
        errors = {t: np.zeros((2, count)) for t in tries}
        for v, view in enumerate(VIEWS):
            scans = [np.load(adni / f"bank_n4_96/{q}_{view}.npy", mmap_mode="r") for q in SPLITS[1:]]
            for i in range(0, count, BATCH):
                rows = np.arange(i, min(i + BATCH, count))
                x = torch.from_numpy(np.stack([scans[0][r] if r < sizes[1] else scans[1][r - sizes[1]] for r in rows])).to(device).float()[:, None]
                for t, ways in tries.items():
                    for other, dc, ds in ways:
                        z = [c[1 - v if other else v][rows if dc is None else donors[dc, rows]]]
                        if s is not None:
                            z.append(np.repeat(mean[v][None], len(rows), 0) if ds == "mean" else s[v][rows if ds is None else donors[ds, rows]])
                        errors[t][v, rows] += each(decoders[v](torch.from_numpy(np.concatenate(z, 1)).to(device)), x).cpu().numpy() / len(ways)
    (out / "style").mkdir(parents=True, exist_ok=True)
    put(out / f"style/{arm}42.npz", **code)
    if style is not None:
        put(out / f"style/{arm}42s.npz", **style)
    put(out / f"errors_{arm}.npz", new=new, **{k.replace(" ", "_"): x for k, x in errors.items()})
    print("rebuilding error, T1 and FLAIR:", {k: np.round(x.mean(1), 4).tolist() for k, x in errors.items()})
    print(f"AFTER DONE {arm}, {n} people, codes within {far:.1e}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
