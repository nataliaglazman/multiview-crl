"""Rules: RULES.md, ../RULES_attempt31.md. read31.py for attempt 31's networks.   python read31.py codes|read|result O --adni A [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS, HOWS, PEOPLE, COPIES, POWER, SHIFT, TURN = (42, 1, 2), ("T1", "FLAIR", "side"), 500, 3, .3, 1.5, 3.0
NAMES = {"t": "attempt 31", "u": "attempt 31, lowest-error step", "q": "L2", "c": "usual", "i": "attempt 24"}


def style_directions(clean, copies):
    """clean (1,121, numbers), copies (500, 3, numbers), both standardised -> scores' directions D_k, their inverse's rows E_k, eigenvalues."""
    w = copies - copies.mean(1, keepdims=True)
    w = w.reshape(-1, w.shape[2])
    sw = w.T @ w / ((COPIES - 1) * len(copies))
    b = clean - clean.mean(0)
    sb = b.T @ b / (len(b) - 1)
    sb[np.diag_indices_from(sb)] += .001 * np.trace(sb) / len(sb)
    low = np.linalg.cholesky(sb)                 # sb = low low.T, so R = low^-T
    r = np.linalg.inv(low).T
    lam, v = np.linalg.eigh(r.T @ sw @ r)
    lam, v = lam[::-1], v[:, ::-1]
    d, e, k = r @ v, v.T @ low.T, int((lam > 1).sum())
    assert np.abs(e @ d - np.eye(len(d))).max() < 1e-6
    return d[:, :k], e[:k], lam


def codes(a):
    import read384 as Q
    import read406 as X
    import score418p as P
    import score418u as U
    import style420 as S
    import torch
    import warm

    import layers409 as L
    import levels_real418 as J

    O, A = a.o, a.adni
    T = O / "style_run"
    (T / "style").mkdir(parents=True, exist_ok=True)
    (T / "parts").mkdir(exist_ok=True)
    P.link(A / "stage418u", O)
    ids = np.load(A / "stage384/ids.npy").astype(str)
    np.save(T / "ids.npy", ids)
    X.people(T, A)
    p, files = Q.people_of(O, "all"), U.found(A)
    mine = A / "stage418p/exports/adni_n4_96_codebatch_predict0_aimlocal418_small256w0_stillown_c512_20k_j1p5_aeenc_scanonly_s42_step20000.npz"
    seen = json.loads((A / "runs" / (mine.stem.rsplit("_step", 1)[0] + ".errors.json")).read_text())
    if sorted(map(int, seen)) != list(range(1250, 20001, 1250)):
        raise SystemExit("A CHECK FAILS: an error is missing")
    low = min(map(int, seen), key=lambda k: sum(seen[str(k)]))
    (O / "errors.json").write_text(json.dumps({"lowest": low, "errors": {k: seen[k] for k in sorted(seen, key=int)}}))
    todo = {"t42": mine, "q42": files["q42"], "i42": files["i42"], "c42": U.base_file(A, "c42")} | ({"u42": mine.with_name(mine.name.replace("step20000", f"step{low:05d}"))} if low != 20000 else {})
    todo = {n: f for n, f in todo.items() if not (T / f"style/{n}x.npz").exists()}
    nets, saved = {}, {}
    for n, f in todo.items():
        run, step = f.stem.rsplit("_step", 1)
        state = torch.load(A / "runs" / run / f"model_{step}.pt", map_location="cpu")["model"]
        nets[n] = [U.network({k.removeprefix(q): w for k, w in state.items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
        saved[n] = Q.code_file(f)[0] if n != "u42" else None   # no saved codes of that step: made here
    if not nets:
        return print("CODES DONE before", flush=True)
    sizes = [1121, 275, 156]
    splits = ("train", "val", "test")
    power = np.random.default_rng([420, 9]).uniform(-S.POWER, S.POWER, (2, len(ids)))   # stage 420's own
    truth = {"moved": np.empty((2, len(ids), 6)), "curve": power}
    got = {n: {c: np.empty((2, len(ids), 512), np.float32) for c in ("clean", "moved", "curve")} | {"copies": np.empty((2, PEOPLE, COPIES, 512), np.float32)} for n in nets}
    chosen = np.sort(np.random.default_rng(0).choice(1121, PEOPLE, replace=False))
    with torch.no_grad():
        for v, view in enumerate(("t1", "flair")):
            rng, twin = (np.random.default_rng([420, v]) for _ in range(2))
            start = 0
            for split in splits:
                bank = np.load(A / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")
                for i in range(0, len(bank), 32):
                    x = torch.from_numpy(np.array(bank[i:i + 32])).float()[:, None]
                    here = slice(start + i, start + i + len(x))
                    truth["moved"][v, here] = np.hstack([twin.uniform(-TURN, TURN, (len(x), 3)), twin.uniform(-SHIFT, SHIFT, (len(x), 3))])
                    scans = {"clean": x, "moved": warm.jitter(x, SHIFT, TURN, rng), "curve": S.curve(x, np.exp(power[v, here]))}
                    for n, pair in nets.items():
                        for c, y in scans.items():
                            got[n][c][v, here] = pair[v](y).numpy()
                start += len(bank)
                if [len(bank)] != [sizes[splits.index(split)]]:
                    raise SystemExit("A CHECK FAILS: other people")
            bank = np.load(A / f"bank_n4_96/train_{view}.npy", mmap_mode="r")
            new = np.random.default_rng([418, 31, v])
            for m in range(COPIES):
                for i in range(0, PEOPLE, 32):
                    rows = chosen[i:i + 32]
                    x = torch.from_numpy(np.array(bank[rows])).float()[:, None]
                    x = warm.jitter(S.curve(x, np.exp(new.uniform(-POWER, POWER, len(rows)))), SHIFT, TURN, new)
                    for n, pair in nets.items():
                        got[n]["copies"][v, i:i + 32, m] = pair[v](x).numpy()
            L.say(f"{view} done")
    Q_put = lambda path, **x: np.savez(path, **x)
    Q_put(T / "style/truth.npz", **truth)
    if "u42" in got:
        saved["u42"] = got["u42"]["clean"].copy()
    out = json.loads((O / "taken_out.json").read_text()) if (O / "taken_out.json").exists() else {}
    for n, x in got.items():
        gap = float((np.abs(x["clean"] - saved[n]) / np.maximum(saved[n].std(1, keepdims=True), 1e-12)).max())
        if not gap <= 1e-2:
            raise SystemExit(f"A CHECK FAILS: {n} gives its saved code only within {gap}")
        mean, sd = x["clean"][:, :1121].mean(1, keepdims=True, dtype=np.float64), x["clean"][:, :1121].std(1, keepdims=True, dtype=np.float64) + 1e-12
        z = {c: (x[c] - mean) / sd for c in ("clean", "moved", "curve")}
        out[n] = {}
        for v in range(2):
            d, e, lam = style_directions(z["clean"][v, :1121], (x["copies"][v] - mean[v]) / sd[v])
            for c in z:
                z[c][v] -= (z[c][v] @ d) @ e
            out[n][("T1", "FLAIR")[v]] = {"taken out": d.shape[1], "largest": lam[:5].round(2).tolist(), "share of the spread between people": float(1 - z["clean"][v, :1121].var(0).sum() / 512)}
        Q_put(T / f"style/{n}.npz", **{c: x[c] for c in z})
        Q_put(T / f"style/{n}x.npz", **{c: y.astype(np.float32) for c, y in z.items()})
        if not (O / f"local/gram_{n}.npz").exists():
            J.save(O, n, list(saved[n]), p)
        J.save(O, f"{n}x", list(z["clean"]), p)
        print("TAKEN OUT", n, json.dumps(out[n]), flush=True)
    (O / "taken_out.json").write_text(json.dumps(out))
    print("CODES DONE", flush=True)


def style_one(T, name):
    import os

    import read420

    os.sched_setaffinity(0, range(os.cpu_count()))
    read420.style(T, name)


def one(O, name, how):
    import local418 as D

    D.SETS[name] = [name]
    D.bias_one(O, name) if how == "bias" else D.read_one(O, name, how)


def protocol(O, A, nets):
    """score418u.protocol for these codes: the same labels, reader and draws of people."""
    import adni_audit as AU
    import score418u as U
    from joblib import Parallel, delayed

    if (O / "protocol_x.npz").exists() and len(np.load(O / "protocol_x.npz").files) == 4 * len(nets):
        return
    ids = np.load(A / "stage384/ids.npy").astype(str)[1121:]
    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    there, lab = np.array([i in info for i in ids]), {}
    for k, (y, keep) in AU.label_codes(info, ids[there]).items():
        if k in ("t1_protocol", "flair_protocol"):
            lab[k] = np.full(len(ids), -1)
            lab[k][there] = y
    code = {n: np.load(O / f"style_run/style/{n}.npz")["clean"][:, 1121:] for net in nets for n in (net, f"{net}x")}
    jobs = [(n, k, v) for n in code for v, k in enumerate(("t1_protocol", "flair_protocol"))]
    got = Parallel(n_jobs=14)(delayed(U.told)(code[n][v], lab[k]) for n, k, v in jobs)
    rng, keep = np.random.default_rng(418), {}
    draws = {k: rng.integers((y >= 0).sum(), size=(1000, (y >= 0).sum())) for k, y in lab.items()}
    for (n, k, _), (said, t, q) in zip(jobs, got):
        right = lambda w: np.mean([(q[w][t[w] == c] == c).mean() for c in np.unique(t[w])])
        keep[f"{n}_{k}"] = np.array([said, *(right(w) for w in draws[k])])
    np.savez(O / "protocol_x.npz", **keep)


def nets_of(O):
    return sorted(json.loads((O / "taken_out.json").read_text()))


def read(a):
    from joblib import Parallel, delayed

    O, nets = a.o, nets_of(a.o)
    Parallel(n_jobs=a.jobs)(delayed(style_one)(O / "style_run", x) for n in nets for x in (n, f"{n}x"))
    print("STYLE READ", flush=True)
    Parallel(n_jobs=a.jobs)(delayed(one)(O, x, h) for n in nets for x in (n, f"{n}x") for h in HOWS)
    protocol(O, a.adni, nets)
    Parallel(n_jobs=a.jobs)(delayed(one)(O, x, "bias") for n in nets for x in (n, f"{n}x"))
    print("READ DONE", flush=True)


def result(a):
    import all371 as X
    import aside418 as S
    import levels_real418 as J
    import local418 as D
    import read406 as V

    O, A, nets, main = a.o, a.adni, nets_of(a.o), X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((Path(S.__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    zero, ten, price = np.zeros(253), np.zeros(10), np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    w = {"R2": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "faint": np.r_[zero, faint / faint.sum(), ten], "lesion": np.r_[(np.array(X.NAMES) == D.LESION).astype(float), zero, ten]}
    said, got, far = np.load(O / "protocol_x.npz"), {}, 0.0
    for n in nets:
        for x in (n, f"{n}x"):
            q = got[x] = {}
            with np.load(O / f"style_run/parts/style_{x}.npz") as d:
                for c in ("curve", "moved"):
                    q[f"{c} read"] = d[f"{c}|read"].mean(0)
                for c in ("clean", "moved", "curve"):
                    q[f"R2, {c} scans"] = 1 - d[f"{c}|measures"][:, :253] @ main
                if x in ("c42", "c1", "c2"):
                    with np.load(A / f"stage420/parts/style_s{x[1:]}.npz") as e:
                        far = max(far, *(float(np.abs(d[k] - e[k]).max()) for k in ("curve|read", "moved|read")))
            for h in HOWS:
                r = 1 - np.load(O / f"reads/{x}_{h}.npy")
                for c, v in w.items():
                    if h == "side" or c == "R2":
                        q[c if h == "side" else f"{c}, {h}"] = r @ v
            b = np.load(O / f"bias/{x}_0_side.npz")
            if np.abs(b["price"] - price).max() > 1e-9:
                raise SystemExit("A CHECK FAILS: other studies")
            q["bias"], q["gentler"] = b["usual"] @ main, b["bias"] @ main
            q["T1 protocol"], q["FLAIR protocol"] = said[f"{x}_t1_protocol"], said[f"{x}_flair_protocol"]
    if not far <= 1e-3:
        raise SystemExit(f"A CHECK FAILS: stage 420's numbers come back within {far}")
    cols, f3 = list(got["q42"]), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    have = {k: [s for s in SEEDS if f"{k}{s}" in nets] for k in NAMES}
    gap = lambda x, y, c: V.ends(J.drawn(np.stack([got[x.format(s)][c] - got[y.format(s)][c] for s in have[x[0]]])))
    taken, out = json.loads((O / "taken_out.json").read_text()), {"stage 420 again": far}
    lines = [f"stage 420's numbers come back within {far:.1e}", "", "network | " + " | ".join(cols) + " | directions out T1, FLAIR"]
    for k, name in NAMES.items():
        if not have[k]:
            continue
        for x, t in (("", "as it is"), ("x", "cleaned")):
            v = out[f"{name}, {t}"] = {c: [float(got[f"{k}{s}{x}"][c][0]) for s in have[k]] for c in cols}
            lines.append(f"{name} ({len(have[k])}), {t} | " + " | ".join(f"{np.mean(v[c]):.3f}" for c in cols) + (" | " + "; ".join(f"{taken[f'{k}{s}']['T1']['taken out']}, {taken[f'{k}{s}']['FLAIR']['taken out']}" for s in have[k]) if x else ""))
    lines.append("")
    for k, name in NAMES.items():
        if not have[k]:
            continue
        v = out[f"{name}, cleaned minus as it is"] = {c: gap(k + "{}x", k + "{}", c) for c in cols}
        lines.append(f"{name}, cleaned minus as it is: " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    pairs = [("t{}", "q{}", "attempt 31 minus L2"), ("t{}", "c{}", "attempt 31 minus usual"), ("t{}", "i{}", "attempt 31 minus attempt 24")] + ([("u{}", "q{}", "attempt 31, lowest-error step, minus L2"), ("u{}", "t{}", "attempt 31, lowest-error step, minus step 20,000")] if have["u"] else [])
    for x, y, t in pairs:
        v = out[t] = {c: gap(x, y, c) for c in cols}
        lines.append(f"{t}: " + "; ".join(f"{c} {f3(q)}" for c, q in v.items()))
    d = out["attempt 31 minus L2"]
    say = {"1 (moved scans)": d["R2, moved scans"][0] >= .015 and d["R2, moved scans"][1] > 0, "2 (scans as they are)": d["R2"][0] >= -.010 and d["R2"][1] > -.020 and d["bias"][0] <= .010 and d["gentler"][0] <= .010, "3 (move read)": d["moved read"][0] <= -.05}
    say["BETTER VERSION, seed 42"] = all(say.values())
    out["rules"] = {k: bool(v) for k, v in say.items()}
    errors = out["errors"] = json.loads((O / "errors.json").read_text())
    lines[1:1] = ["RULES: " + "; ".join(f"{k}: {'YES' if v else 'NO'}" for k, v in say.items()), f"second task's error on 159 people (T1, FLAIR), lowest at step {errors['lowest']}: " + "; ".join(f"{k}: {v[0]:.3f}, {v[1]:.3f}" for k, v in errors["errors"].items())]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    import read31   # so that workers load these functions by name

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=14)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    getattr(read31, a.what)(a)
