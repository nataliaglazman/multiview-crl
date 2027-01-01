"""RULES.md M1, M2, M4 on stage 413's networks.   py26.sh sim_moved.py OUT      (warm.py of stage 267 is loaded first)"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
C, D = H.parents[1], H.parents[2]
sys.path[:0] = [str(C / "stage267"), str(H)]
import warm  # noqa: E402

sys.path[:0] = [str(C / f"stage{k}") for k in (277, 413, 302)] + [str(D)]
import law418 as W  # noqa: E402
import price418 as M  # noqa: E402
import slopes418 as Z  # noqa: E402
import torch  # noqa: E402

DRAWS, STEPS, SHIFT, TURN, KINDS = 4, (2000, 4000, 8000, 12000, 16000, 20000), 2.0, 3.0, {"new": (6, 7, 8, 9), "old": (6, 7)}
CARD = warm.pick_device()


class Moved:
    """A split's scans under move `draw` (None: unmoved), made batch by batch from the start; every pass gives the same moves. T1 and FLAIR have streams of their own."""

    def __init__(self, bank, split, draw):
        self.x = [np.load(f"{bank}/{split}_{v}.npy", mmap_mode="r") for v in ("t1_04", "flair")]
        self.draw, self.split = draw, ("train", "test").index(split)

    def __len__(self):
        return len(self.x[0])

    def one(self, v, i):
        if i == 0:
            self.rng = getattr(self, "rng", {}) | {v: np.random.default_rng([41841, self.split, v, self.draw or 0])}
        y = torch.from_numpy(np.asarray(self.x[v][i:i + 32], np.float32)).to(CARD)[:, None]
        return y if self.draw is None else warm.jitter(y, SHIFT, TURN, self.rng[v])

    def images(self, rows, device):
        """warm.features asks for rows in order, 32 at a time: T1 rows, then FLAIR rows."""
        assert rows[0] % 32 == 0
        return torch.cat([self.one(v, int(rows[0])) for v in range(2)])


def scans(bank, split, v, draw, on=None):
    """People x voxels (those in `on`), on the processor."""
    m = Moved(bank, split, draw)
    out = None
    for i in range(0, len(m), 32):
        y = m.one(v, i)[:, 0].flatten(1)
        y = y if on is None else y[:, on]
        if out is None:
            out = torch.empty(len(m), y.shape[1])
        out[i:i + 32] = y.cpu()
    return out


def fitted(train, y, groups, new):
    """Straight line on the columns of train; penalty per column of y by leaving one person's copies out. -> predictions for each of new, left-out error."""
    n, m = len(train), train.mean(0)
    x = train - m
    k = torch.zeros(n, n, dtype=torch.float64, device=CARD)
    for i in range(0, x.shape[1], 8192):
        z = x[:, i:i + 8192].to(CARD)
        k += (z @ z.T).double()
    lam, u = torch.linalg.eigh(k)
    lam = lam.clamp(min=0)
    t = torch.as_tensor(y, dtype=torch.float64, device=CARD)
    mean = t.mean(0)
    t = t - mean
    ut, copies = u.T @ t, n // groups
    ug = u.view(copies, groups, n).transpose(0, 1)      # rows are copy after copy of the same people
    eye, best, w, left = torch.eye(copies, dtype=torch.float64, device=CARD), None, None, None
    for q in lam[-1] * torch.logspace(-8, 1, 28, dtype=torch.float64, device=CARD):
        s = lam / (lam + q)
        r = (t - u @ (s[:, None] * ut)).view(copies, groups, -1).transpose(0, 1)
        hat = (ug * s) @ ug.transpose(1, 2) + 1 / n
        miss = torch.linalg.solve(eye - hat, r)   # people x copies x columns, the person left out
        e = (miss ** 2).mean((0, 1))
        a = u @ (ut / (lam + q)[:, None])
        if best is None:
            best, w, left = e, a, miss.clone()
        else:
            on = e < best
            best, w, left = torch.where(on, e, best), torch.where(on, a, w), torch.where(on, miss, left)
    line = (x.T @ w.float().cpu())
    return [((z - m) @ line).double().numpy() + mean.cpu().numpy() for z in new], best.cpu().numpy(), (t.view(copies, groups, -1) - left.transpose(0, 1) + mean).cpu().numpy()


def readings(bank, own):
    """{draw or None: (T1, FLAIR) predictions of the eight own parts for the 1,000 new people}."""
    out, home = {d: [] for d in (*range(DRAWS), None)}, {d: [] for d in range(DRAWS)}
    for v in range(2):
        x = np.load(f"{bank}/train_{('t1_04', 'flair')[v]}.npy", mmap_mode="r")
        on = torch.from_numpy((np.asarray(x[:], np.float32).std(0) > 0).ravel()).to(CARD)   # voxels that vary between unmoved training people
        a = torch.empty(2000 * DRAWS, int(on.sum()))
        for d in range(DRAWS):
            a[2000 * d:2000 * (d + 1)] = scans(bank, "train", v, d, on)
        new = [scans(bank, "test", v, d, on) for d in out]
        y = np.tile(own["train"], (DRAWS, 1))
        got, e, mine = fitted(a, y, 2000, new)
        m, sd = a.mean(0), a.std(0)
        sd = torch.maximum(sd, torch.quantile(sd[torch.randperm(len(sd), generator=torch.Generator().manual_seed(0))[:200000]], .05))
        a.sub_(m).div_(sd).clamp_(-5, 5)
        got2, e2, mine2 = fitted(a, y, 2000, [((z - m) / sd).clamp(-5, 5) for z in new])
        del a, new
        for d, p, q in zip(out, got, got2):
            out[d].append(np.where(e2 < e, q, p))
        for d in home:
            home[d].append(np.where(e2 < e, mine2[d], mine[d]))   # training people, each read without the person's own copies
        print("reader", ("T1", "FLAIR")[v], "equal spread chosen for", (e2 < e).tolist(), "left out", np.minimum(e, e2).round(3).tolist(), flush=True)
    return out, home


def main(out):
    import bundle277
    import causal_bundle
    import wide413

    truth, (names, test) = D / "bank_causal_nofield_fixedpos_s302a", wide413.truth()
    own = {}
    for s in ("train", "test"):
        z = np.load(truth / f"{s}_zc.npy").astype(np.float64)
        own[s] = np.insert(np.asarray(causal_bundle.own_noise(z, str(truth), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    if np.abs(own["test"] - test).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other own parts")
    f, spot, js, lines = own["test"], names.index("spot"), {}, []
    r2 = lambda p: 1 - ((f - p) ** 2).mean(0) / f.var(0)
    show = lambda x, n=2: " ".join(f"{a} {b:.{n}f}" for a, b in zip(names, x))
    below = 0
    for kind, seeds in KINDS.items():
        bank = str(truth) + ("_quiet398" if kind == "new" else "")
        said, home = readings(bank, own)
        agree = {d: np.array([np.corrcoef(p[0][:, j], p[1][:, j])[0, 1] for j in range(8)]) for d, p in said.items()}
        moved = np.mean([agree[d] for d in range(DRAWS)], 0)
        word = "turned up" if kind == "new" else "as drawn"
        js[kind] = {"agreement, moved": moved.tolist(), "agreement, unmoved, same reader": agree[None].tolist(), "R2 moved": np.mean([[r2(q) for q in said[d]] for d in range(DRAWS)], 0).tolist(), "R2 unmoved": [r2(q).tolist() for q in said[None]]}
        lines += [f"{word}: agreement on moved scans: {show(moved)}", f"{word}: agreement on unmoved scans, same reader: {show(agree[None])}", *(f"{word}: R2 of the reader, moved, {w}: {show(q)}" for w, q in zip(("T1", "FLAIR"), js[kind]["R2 moved"]))]
        lines += [f"{word}: R2 of the reader, unmoved, {w}: {show(q)}" for w, q in zip(("T1", "FLAIR"), js[kind]["R2 unmoved"])]
        print("\n".join(lines[-6:]), flush=True)
        train, plain_train, new = Moved(bank, "train", 100), Moved(bank, "train", None), {d: Moved(bank, "test", d) for d in (*range(DRAWS), None)}
        again = {d: Moved(bank, "train", d) for d in range(DRAWS)}
        for s in seeds:
            run = D / "runs" / f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{'_quiet398' if kind == 'new' else ''}_nb1999_codebatch_predict0_c512_20k_s{s}"
            _, model, pool, _, _ = bundle277.load(run, CARD)
            for step in STEPS:
                state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
                model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])

                def code(x):
                    return np.stack(warm.features(model, x, CARD, pool=pool)["code"]).astype(np.float32)

                with np.load(C / f"stage413/codes/{kind}_512_{s}_course.npz") as d:
                    saved = d[f"test_{step}"]
                a, b, still = code(train), {d: code(x) for d, x in new.items()}, code(plain_train)
                gap = float((np.abs(b[None] - saved) / saved.std(1, keepdims=True).clip(1e-9)).max())
                if not gap < 1e-2:
                    raise SystemExit(f"A CHECK FAILS: {kind} {s} {step} gives its saved codes only within {gap}")
                q = js[f"{kind} {s} {step}"] = {"moved": [], "gap to the saved codes": gap}
                for d in (*range(DRAWS), None):
                    c = [M.standard((still if d is None else a)[v], b[d][v]) for v in range(2)]
                    law, idx = W.line(*c)[0], M.batches(*c, False)
                    gone, whole = Z.plain(*c, f, idx)
                    u, w = said[d]
                    row = {"crossing": float(law["crossing"]), "level": float(law["level_of_the_law"]), "loss": whole, "plain": gone.tolist()}
                    if d is not None:
                        row["price"] = M.priced(*c, u, w, f, False)[0][:, 0].tolist()
                        g1, g2 = Z.beyond(u, c[0]), Z.beyond(w, c[1])
                        both = np.array([Z.slopes(*c, g1[:, j], g2[:, j], idx) for j in range(8)])
                        row |= {"pull": both[:, 0].tolist(), "room": both[:, 1].tolist()}
                        q["moved"].append(row)
                    else:
                        q["unmoved"] = row
                rows = []   # the same on the training people, all the training loss ever sees (relay of 08:18 GMT)
                for d in range(DRAWS):
                    b2 = code(again[d])
                    c = [M.standard(a[v], b2[v]) for v in range(2)]
                    u, w = home[d]
                    idx = M.batches(*c, False)
                    g1, g2 = Z.beyond(u, c[0]), Z.beyond(w, c[1])
                    both = np.array([Z.slopes(*c, g1[:, j], g2[:, j], idx) for j in range(8)])
                    p, _, whole = M.priced(*c, u, w, own["train"], False)
                    rows.append({"loss": whole, "price": p[:, 0].tolist(), "pull": both[:, 0].tolist(), "room": both[:, 1].tolist()})
                q["training people, moved"] = {k: np.mean([r[k] for r in rows], 0).tolist() for k in rows[0]}
                mean = {k: np.mean([r[k] for r in q["moved"]], 0) for k in q["moved"][0]}
                q["mean"] = {k: np.asarray(x).tolist() for k, x in mean.items()}
                hit = moved[spot] < mean["level"]
                below += bool(hit) and step == 20000
                lines += [f"{word} seed {s} step {step}: moved: loss {mean['loss']:.3f}, directions run out at {mean['crossing']:.3f}, level of the law {mean['level']:.3f}; the spot's agreement {moved[spot]:.3f} is {'below' if hit else 'NOT below'} (unmoved: loss {q['unmoved']['loss']:.3f}, {q['unmoved']['crossing']:.3f}, {q['unmoved']['level']:.3f})"]
                lines += [f"   {n} x 1000: {show(1000 * np.asarray(x), 1)}" for n, x in (("price, moved", mean["price"]), ("plain, moved", mean["plain"]), ("plain, unmoved", q["unmoved"]["plain"]))]
                lines += [f"   price, moved, % of the loss: {show(100 * mean['price'] / mean['loss'], 1)}", *(f"   {n}: {show(mean[n], 3)}" for n in ("pull", "room"))]
                t = q["training people, moved"]
                lines += [f"   TRAINING PEOPLE, moved: loss {t['loss']:.4f}; price x 1000: {show(1000 * np.array(t['price']), 2)}; % of the loss: {show(100 * np.array(t['price']) / t['loss'], 1)}; pull {show(t['pull'], 3)}; room {show(t['room'], 3)}"]
                print("\n".join(lines[-7:]), flush=True)
    js["PREDICTION"] = "HOLDS" if below >= 5 else "FAILS"
    lines.insert(0, f"PREDICTION {js['PREDICTION']}: the spot's agreement on moved scans is below the level of the law at step 20,000 in {below} of 6 networks")
    price = lambda s, step: np.array(js[f"new {s} {step}"]["mean"]["price"])   # RULES_price.md's predictions 2 and 3, on moved scans
    fell = [price(s, 20000)[spot] <= .5 * price(s, 2000)[spot] for s in KINDS["new"]]
    low = [int(np.argsort(np.argsort(price(s, 20000)))[spot]) + 1 for s in KINDS["new"]]
    js["PRICE 2"], js["PRICE 3"] = "HOLDS" if sum(fell) >= 3 else "FAILS", "HOLDS" if sum(r <= 2 for r in low) >= 3 else "FAILS"
    lines[1:1] = [f"PRICE, MOVED SCANS, PREDICTION 2 {js['PRICE 2']}: the spot's price fell by half or more in {sum(fell)} of 4", f"PRICE, MOVED SCANS, PREDICTION 3 {js['PRICE 3']}: the spot's place from the lowest price at step 20,000: {low}"]
    Path(out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    Path(out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nMOVED DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
