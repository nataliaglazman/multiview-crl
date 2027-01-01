"""Stage 407, part 1b: check407.py with the planted spot as an eighth factor (RULES.md, "Change to part 1b"). check407.py is imported, not changed.

    python check407_spot.py codes                (GPU; the 30 later scan-only codes, loaded as stage 378's extract.py does; no verdict opened)
    python check407_spot.py predict              (predictions.json in out_s302a, out_s283h and, together, out_spot; also predictions_seven.json)
    python check407_spot.py read                 (after the fingerprints)
    python check407_spot.py verdict TRUTH.json   (both banks together, eight factors and seven)
    python check407_spot.py selftest             (made-up codes: the formula with seven names equals check407.forecast)
"""
import hashlib, json, os, sys, time
from argparse import Namespace
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import check407 as K
D = K.D
OUT = {"faint": S / "out_s302a", "strong": S / "out_s283h"}
BANK = {"faint": D / "bank_causal_nofield_fixedpos_s302a", "strong": D / "bank_causal_nofield_fixedpos_s283h_s351"}
LINK, OWN = {"faint": 0.6, "strong": 0.0}, {"faint": 0.8, "strong": 1.0}                # the spot's value = LINK * brain + OWN * column 3
NAMES = K.NAMES + ["spot"]
MOVES = K.MOVES + [("alone", "spot"), ("fixed", "brain")]                             # the order draw_spot407.py drew them in
STEP = {**K.STEP, "spot": 1.0}


def population(which, draws=200000):
    """check407.population over eight: the same draws, with the spot's value and its own part added."""
    import torch, own_variation
    scm, scale, bend = own_variation.scm_settings(); r = np.random.default_rng(407); u = r.normal(size=(draws, scm["n_dims"])); z = np.zeros_like(u)
    assert not len(scm["parents"][3])
    for d in range(scm["n_dims"]):
        p = scm["parents"][d]; z[:, d] = own_variation.mechanism(torch.as_tensor(z[:, p]) @ scm["weights"][d].double(), bend).numpy() + scale * u[:, d] if p else u[:, d]
    z8 = np.column_stack([z[:, K.COLS], LINK[which] * z[:, 0] + OWN[which] * u[:, 3]]); u8 = np.column_stack([u[:, K.COLS], u[:, 3]])
    both = np.cov(z8.T, u8.T); return both[:8, :8], both[:8, 8:], u8.std(0)


def summary(M, names):
    M = (M + M.T) / 2; w, V = np.linalg.eigh(M); return dict(own=dict(zip(names, np.diag(M).round(4).tolist())), worst=round(float(w[0]), 4), mixture=dict(zip(names, V[:, 0].round(3).tolist())))


def forecast(changed, rest, kept, S_, A, sd, names, moves, still):
    """check407.forecast for any list of factors. ``still``: which kind of move is "alone" for a factor, if not "alone"."""
    unit = np.array([1.0 if kind == "follow" else STEP[n] for kind, n in moves]); X = rest - rest.mean(0); m, p = X.shape; C = X.T @ X / (m - 1); C = C + 1e-6 * np.trace(C) / p * np.eye(p); Ci = np.linalg.inv(C) * (m - p - 2) / (m - 1)
    d = (changed[:, :, 0] - changed[:, :, 1]) / unit[None, :, None] * kept[:, :, None] @ np.linalg.cholesky(Ci); k = kept.astype(float); total = d.sum(0); H = (total @ total.T - np.einsum("ijp,ikp->jk", d, d)) / (np.outer(k.sum(0), k.sum(0)) - k.T @ k)
    one = [moves.index((still.get(n, "alone"), n)) for n in names]; alone = H[np.ix_(one, one)]
    where = [moves.index(("follow", n)) if n in K.CAUSES else j for n, j in zip(names, one)]; own_unit = np.array([1.0 if n in K.CAUSES else STEP[n] for n in names]); w, V = np.linalg.eigh(S_); root = V * np.sqrt(w) @ V.T
    return dict(main=summary(A.T @ alone @ A / np.outer(sd, sd), names), exact=summary(H[np.ix_(where, where)] * np.outer(own_unit, own_unit), names), simple=summary(root @ alone @ root, names))


def codes(_):
    import torch
    sys.path[:0] = [str(D / "causal/stage378"), str(D / "causal/stage267"), str(D.parents[1] / "out/regional_pilot_20261028/shim")]
    import inventory, warm
    os.chdir(D.parents[1]); torch.set_num_threads(2); dev = torch.device("cuda"); t = time.time(); nets = {"faint": [], "strong": []}
    for group, seed, name, folder, bank, path in inventory.challenge():
        rep, model, pool, residual, step = warm.load_ae_run(folder, dev); assert not residual and step == 20000 and pool.units == 11
        assert (D.parents[1] / rep["args"]["bank"]).resolve() == BANK[bank].resolve(); nets[bank].append((Path(folder).name, (model.encoder.eval(), model.encoder_v1.eval()), path))
    print({k: len(v) for k, v in nets.items()}, flush=True)
    for bank, group in nets.items():
        kept = np.load(OUT[bank] / "kept.npy"); n, m = kept.shape; assert m == len(MOVES); C = [[[], []] for _ in group]; R = [[[], []] for _ in group]

        @torch.inference_mode()
        def encode(array, v, into, batch=64):
            for s in range(0, len(array), batch):
                x = torch.from_numpy(np.asarray(array[s : s + batch], dtype=np.float32)[:, None]).to(dev)
                for q, (_, nets2, _) in enumerate(group): into[q][v].append(nets2[v].net(x).cpu().numpy())

        for v, key in enumerate(K.KEYS):
            encode(np.load(OUT[bank] / f"{key}.npy", mmap_mode="r").reshape(-1, 64, 64, 64), v, C); encode(np.load(BANK[bank] / f"test_{key}.npy", mmap_mode="r"), v, R)
        (OUT[bank] / "codes").mkdir(exist_ok=True); worst = 0.0
        for q, (name, _, path) in enumerate(group):
            test = np.stack([np.concatenate(R[q][v]) for v in (0, 1)]); changed = np.stack([np.concatenate(C[q][v]) for v in (0, 1)]).reshape(2, n, m, 2, -1)
            with np.load(path) as a: ref = np.stack([a["emb_view1"], a["emb_view2"]])
            worst = max(worst, float(np.sqrt(((test - ref) ** 2).mean((1)) / ref.var(1)).max())); np.savez(OUT[bank] / "codes" / f"{name}.npz", changed=changed, test=test)
        print(bank, len(group), f"codes; furthest from the saved codes {worst:.2g} of a spread; {time.time() - t:.0f} s", flush=True)


def predict(_):
    both, both7 = {}, {}
    for bank, out in OUT.items():
        kept = np.load(out / "kept.npy"); n = len(kept); known, known7 = population(bank), K.population(); got, got7 = {}, {}; still = {"brain": "fixed"}
        for f in sorted((out / "codes").glob("*.npz")):
            z = np.load(f); got[f.stem], got7[f.stem] = {}, {}
            for q, v in enumerate(("T1", "FLAIR")):
                c, rest = z["changed"][q].astype(float), z["test"][q, n:].astype(float); got[f.stem][v] = forecast(c, rest, kept, *known, NAMES, MOVES, still)
                got[f.stem][v]["halves"] = [{k: h["main"][k] for k in ("own", "worst")} for h in (forecast(c[t], rest, kept[t], *known, NAMES, MOVES, still) for t in (slice(0, n // 2), slice(n // 2, n)))]
                got7[f.stem][v] = K.forecast(c[:, :12], rest, kept[:, :12], *known7)
        for name, g in (("predictions.json", got), ("predictions_seven.json", got7)):
            (out / name).write_text(json.dumps(g, indent=1)); print(bank, name, len(g), "codes; sha256", hashlib.sha256((out / name).read_bytes()).hexdigest())
        halves = np.array([[list(h["own"].values()) for h in g[v]["halves"]] for g in got.values() for v in g]); print("  two halves differ by", round(float(np.abs(halves[:, 0] - halves[:, 1]).mean()), 3), "(own shares, average)")
        both.update(got); both7.update(got7)
    for folder, g in (("out_spot", both), ("out_spot_seven", both7)): (S / folder).mkdir(exist_ok=True); (S / folder / "predictions.json").write_text(json.dumps(g, indent=1))


def read(_):
    import causal_bundle, own_directions
    both, both7 = {}, {}
    for bank, out in OUT.items():
        zc = np.load(BANK[bank] / "test_zc.npy").astype(np.float64); own = np.column_stack([causal_bundle.own_noise(zc, str(BANK[bank]), K.COLS), zc[:, 3]])
        for f in sorted((out / "codes").glob("*.npz")):
            z = np.load(f)["test"].astype(np.float64); both[f.stem], both7[f.stem] = {}, {}
            for q, v in enumerate(("T1", "FLAIR")):
                c, o = own_directions.standardized(z[q]), own_directions.standardized(own); one = {k: round(float(own_directions.explained(c, o[:, [j]])[0][0]), 4) for j, k in enumerate(NAMES)}
                both[f.stem][v] = dict(own=one, worst=round(float(own_directions.explained(c, o)[0][-1]), 4)); both7[f.stem][v] = dict(own={k: one[k] for k in K.NAMES}, worst=round(float(own_directions.explained(c, o[:, :7])[0][-1]), 4))
    for folder, g in (("out_spot", both), ("out_spot_seven", both7)): (S / folder / "read.json").write_text(json.dumps(g, indent=1))
    print(len(both), "codes read")


def verdict(argv):
    seven = list(K.NAMES)
    for folder, names in (("out_spot", NAMES), ("out_spot_seven", seven)):
        print("=====", folder); K.NAMES = names; K.verdict(Namespace(out=str(S / folder), truth=argv[0]))
    truth = json.loads(Path(argv[0]).read_text()); P, R = (json.loads((S / "out_spot" / f"{x}.json").read_text()) for x in ("predictions", "read"))
    for label in (0, 1):
        k = [n for n in P if truth[n] == label]; g = lambda T, *a: round(float(np.mean([[__import__("functools").reduce(lambda x, y: x[y], (v,) + a, T[n]) for v in ("T1", "FLAIR")] for n in k])), 3)
        print("complete" if label else "incomplete", len(k), "codes; spot's own share, mean: predicted main", g(P, "main", "own", "spot"), "exact", g(P, "exact", "own", "spot"), "read by a straight line", g(R, "own", "spot"),
              "| our own reading of the worst mixture of eight under .40 in", sum(min(R[n][v]["worst"] for v in ("T1", "FLAIR")) < 0.4 for n in k))


def selftest(_):
    r = np.random.default_rng(0); worst = 0.0; known7 = K.population(); c = r.normal(size=(150, 12, 2, 11)); rest = r.normal(size=(850, 11)) @ r.normal(size=(11, 11)); kept = r.random((150, 12)) > 0.02
    a, b = K.forecast(c, rest, kept, *known7), forecast(c, rest, kept, *known7, K.NAMES, K.MOVES, {})
    for bank in OUT:                                                                         # a code that is u itself holds all eight; without the spot's part it misses it
        S8, A8, sd = population(bank); print(bank, "same as check407 with seven:", a == b, "| cov(spot, brain)", round(S8[0, 7], 3), "| cov with seven unchanged", bool(np.allclose(S8[:7, :7], known7[0])))
        L = A8 / sd  # to first order z = B u; for a code = B^-1 z the "alone" change of factor j is column j of B^-1
        G = np.linalg.inv(L).T; u = r.normal(size=(850, 8)); moves8 = np.zeros((150, 14, 2, 8)); idx = [MOVES.index(("fixed" if n == "brain" else "alone", n)) for n in NAMES]
        for j, i in enumerate(idx): moves8[:, i, 0], moves8[:, i, 1] = G[j] * STEP[NAMES[j]] / 2, -G[j] * STEP[NAMES[j]] / 2
        for keep in (8, 7): f = forecast(moves8[..., :keep], u[:, :keep], np.ones((150, 14), bool), S8, A8, sd, NAMES, MOVES, {"brain": "fixed"})["main"]; print("  code with", keep, "own parts: worst", f["worst"], "spot", f["own"]["spot"])


if __name__ == "__main__": globals()[sys.argv[1]](sys.argv[2:])
