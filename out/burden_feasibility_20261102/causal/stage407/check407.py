"""Stage 407: change one factor in the scan and see how far the code moves (rules in causal/stage407/RULES.md).
No training. Simulated brains only.

    python check407.py draw OUT --bank BANK [--people 300] [--workers 6]
    python check407.py codes OUT --bank BANK RUN [RUN ...] [--untrained]      (codes of the changed scans and of stored test people)
    python check407.py predict OUT                                            (writes predictions.json; opens no verdict, no factor of any person)
    python check407.py read OUT --bank BANK                                   (what the codes really hold; only after predictions.json is fingerprinted)
    python check407.py verdict OUT --truth TRUTH.json                         (TRUTH.json = {run folder name: 1 if complete, 0 if not})

Two kinds of change, each up and down by half the spread of the factor's own part, person by person, same random draws:
  alone    one factor moves and every other factor keeps its value (7 factors)
  follow   the factor's own part moves and the factors it causes follow by the simulation's rule (5 factors have such; for lr and
           sulcal, which cause nothing, it is the same change)
Predicted for each code and scan, with u the seven own parts, z the seven factors, H = G C^-1 G', G = the average change of the code
per unit of each factor (people 0 to n-1), C = the spread of the code over people n to 999, who are not redrawn:
  main     D^-1/2 A' H A D^-1/2, H from "alone"; A = Cov(z, u), D = Var(u) from fresh draws of the simulation's rule, no pictures
  exact    H from "follow", u in units of its spread (Stein's identity: this is what a straight-line reader finds)
  simple   S^1/2 H S^1/2, H from "alone", S = Cov(z): needs only how the factors vary together
Diagonal = share of each factor's own part that the code holds; smallest eigenvalue = its worst mixture. H is summed over pairs of
DIFFERENT people, so noise in the average change adds nothing on average."""
import argparse, hashlib, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
D = S.parents[1]
if (D / "bank.py").exists(): sys.path[:0] = [str(D), str(D.parents[1])]
FACTORS = {"brain": 0, "ventricle": 1, "burden": 2, "thickness": 5, "temporal": 6, "lr": 7, "sulcal": 8}
NAMES = list(FACTORS); COLS = list(FACTORS.values())
STEP = {n: (1.0 if n in ("brain", "lr") else 0.4) for n in NAMES}            # the spread of each own part; the move is half of it up and half down
KEYS = (os.environ.get("T1KEY", "t1_04"), "flair")                            # the scans' names in the bank
CAUSES = [n for n in NAMES if n not in ("lr", "sulcal")]                        # the factors that cause another one
MOVES = [("alone", n) for n in NAMES] + [("follow", n) for n in CAUSES]


def shift(z, kind, name, delta, scm, scale, bend):
    """What to add to the nine factors ``z`` of one person: ``delta`` on one factor, alone or with the factors it causes."""
    import own_variation as O, torch
    d = FACTORS[name]; new = z.copy(); new[d] += delta
    if kind == "follow":
        rule = lambda v, k: O.mechanism(torch.as_tensor(v[scm["parents"][k]]) @ scm["weights"][k].double(), bend).item()
        for k in range(d + 1, len(z)):
            if scm["parents"][k]: new[k] = z[k] + rule(new, k) - rule(z, k)                  # the person's own part of k stays
    return new - z


def dataset(bank, amps=None, radius=None, t1_value=0.4):
    """Stage 278's effect.dataset, with the training size read from the bank."""
    import torch
    import bank as B
    import training.main_conv_synthetic as T

    def make(which, size):
        args = B.run_args(t1_value, radius, None, False, True)
        if amps:
            scale = [1.0] * 9
            for name, value in amps.items(): scale[FACTORS[name]] = float(value)
            args.synthetic_content_amp_scale = scale
        ds = T.make_dataset(args, which, size); ds._inner.scm = B.causal_scm(args.seed)
        B.set_field(ds._inner.renderer, "off"); B.set_gain(ds._inner.renderer, "on"); B.set_position(ds._inner.renderer, "fixed"); return ds

    train = make("train", len(np.load(f"{bank}/train_zc.npy", mmap_mode="r"))); train[0]
    ds = make("test", len(np.load(f"{bank}/test_zc.npy", mmap_mode="r"))); ds[0]
    ds._fixed_mean, ds._fixed_scale = train._fixed_mean, train._fixed_scale
    move = {"delta": None}; real = ds._inner.renderer.render_structure

    def structure(z_content, *a, **k):
        if move["delta"] is not None: z_content = z_content + torch.as_tensor(move["delta"], dtype=z_content.dtype)
        return real(z_content, *a, **k)

    ds._inner.renderer.render_structure = structure; return ds, move


class Residual:
    """The bank's own normative residual for a new scan (residual_bank.py, 16 directions)."""
    def __init__(self, bank):
        import residual_bank as R
        self.R = R; sample = np.asarray(np.load(f"{bank}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32); self.mask = (sample != 0).mean(0) >= 0.5; self.par = {}
        for key in KEYS:
            data = np.load(f"{bank}/basis_{key}.npz"); mean, basis = data["mean"], data["basis"][:, : R.K]; train = np.load(f"{bank}/train_{key}.npy", mmap_mode="r")
            self.par[key] = (mean, basis, float(np.std([R.remove_anatomy(train[i], self.mask, mean, basis) for i in range(min(200, len(train)))])))
    def __call__(self, scan, key):
        mean, basis, scale = self.par[key]; out = np.zeros(self.mask.shape, dtype=np.float32); out[self.mask] = self.R.remove_anatomy(scan, self.mask, mean, basis) / scale; return out.astype(np.float16)


def scans(ds, i):
    item = ds[i]; return [item["image"][v][0].numpy().astype(np.float16) for v in (0, 1)], np.asarray(item["gt_latents"]["z_content"], dtype=np.float64)[:9]


def chunk(job):
    import torch, own_variation
    out, bank, start, stop, res, opts = job; torch.set_num_threads(1); rows = []; rule = own_variation.scm_settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds, move = dataset(bank, **opts); residual = Residual(bank) if res else None
        put = {k: np.load(f"{out}/{k}.npy", mmap_mode="r+") for k in KEYS + (tuple(f"{k}_res" for k in KEYS) if res else ())}; kept = np.load(f"{out}/kept.npy", mmap_mode="r+")
        stored = {k: np.load(f"{bank}/test_{k}.npy", mmap_mode="r") for k in put}
        for i in range(start, stop):
            move["delta"] = None; base, latents = scans(ds, i); accepted = ds._inner._accepted_attempt[i]; worst = [0.0, 0.0, 0.0]
            for v, key in enumerate(KEYS):
                worst[0] = max(worst[0], float(np.abs(base[v].astype(np.float32) - stored[key][i].astype(np.float32)).max()))
                if res and i % 10 == 0: worst[1] = max(worst[1], float(np.abs(residual(base[v], key).astype(np.float32) - stored[f"{key}_res"][i].astype(np.float32)).max()))
            if i == start:
                move["delta"] = np.zeros(9); ds._inner._accepted_attempt[i] = accepted; again, _ = scans(ds, i); worst[2] = float(max(np.abs(a.astype(np.float32) - b.astype(np.float32)).max() for a, b in zip(base, again)))
            for j, (kind, name) in enumerate(MOVES):
                fine = True
                for s, sign in enumerate((1.0, -1.0)):
                    move["delta"] = shift(latents, kind, name, sign * STEP[name] / 2, *rule); ds._inner._accepted_attempt[i] = accepted; images, moved = scans(ds, i); fine &= bool(np.array_equal(moved, latents))      # else the generator drew this person anew
                    for v, key in enumerate(KEYS):
                        put[key][i, j, s] = images[v]
                        if res: put[f"{key}_res"][i, j, s] = residual(images[v], key)
                kept[i, j] = fine
            ds._inner._accepted_attempt[i] = accepted; rows.append(worst)
    for a in put.values(): a.flush()
    kept.flush(); return rows


def draw(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); n = a.people; res = Path(f"{a.bank}/basis_flair.npz").exists()
    for k in KEYS + (tuple(f"{k}_res" for k in KEYS) if res else ()): np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=np.float16, shape=(n, len(MOVES), 2, 64, 64, 64)).flush()
    np.lib.format.open_memmap(out / "kept.npy", mode="w+", dtype=bool, shape=(n, len(MOVES))).flush()
    opts = json.loads(a.options); step = max(1, n // (a.workers * 3)); t = time.time(); rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for part in pool.map(chunk, [(a.out, a.bank, s, min(s + step, n), res, opts) for s in range(0, n, step)]): rows += part; print(f"drawn {len(rows)} of {n}, {time.time() - t:.0f} s", flush=True)
    r = np.array(rows).max(0); kept = np.load(out / "kept.npy"); note = dict(bank=a.bank, people=n, options=opts, residual=res, redraw_differs_scan=float(r[0]), redraw_differs_residual=float(r[1]), zero_move_differs=float(r[2]), kept=dict(zip(map(" ".join, MOVES), kept.sum(0).tolist())))
    (out / "draw.json").write_text(json.dumps(note, indent=1)); print(json.dumps(note))


def codes(a):
    import torch, code_audit, warm, causal_bundle
    dev = torch.device(a.device); out = Path(a.out); note = json.loads((out / "draw.json").read_text()); n = note["people"]; nets = []
    for r in a.runs:
        report, model, pool, residual, step = code_audit.load_run(Path(r), dev, trained=not a.untrained)
        if a.untrained: causal_bundle.calibrate(model, pool, warm.Bank(a.bank, "train", KEYS[0], residual=residual), dev); model.eval(); pool.eval()
        nets.append((Path(r).name, model, pool, residual))
    copies = {k: np.load(out / f"{k}.npy", mmap_mode="r") for k in KEYS + (tuple(f"{k}_res" for k in KEYS) if note["residual"] else ())}; test = {k: np.load(f"{a.bank}/test_{k}.npy", mmap_mode="r") for k in copies}; total = len(test[KEYS[0]])

    @torch.inference_mode()
    def encode(arrays, take):
        x = [np.stack([np.asarray(arrays[k][take], dtype=np.float32)] + ([np.asarray(arrays[f"{k}_res"][take], dtype=np.float32)] if note["residual"] else []), 1) for k in KEYS]; x = torch.from_numpy(np.concatenate(x)).to(dev); got = []
        for _, model, pool, residual in nets: got.append(torch.cat([pool.head(p) for p in pool.pooled(model._encode(x if residual else x[:, :1], 2, None))])[:, : pool.units].cpu().numpy().reshape(2, len(x) // 2, -1))
        return got

    t = time.time(); C = [[] for _ in nets]; R = [[] for _ in nets]; flat = {k: v.reshape(-1, 64, 64, 64) for k, v in copies.items()}
    rows = n * len(MOVES) * 2
    for s in range(0, rows, a.batch):
        for q, z in enumerate(encode(flat, slice(s, min(s + a.batch, rows)))): C[q].append(z)
    print(f"changed scans coded, {time.time() - t:.0f} s", flush=True)
    for s in range(0, total, a.batch):
        for q, z in enumerate(encode(test, slice(s, min(s + a.batch, total)))): R[q].append(z)
    (out / "codes").mkdir(exist_ok=True)
    for q, (name, *_ ) in enumerate(nets): c = np.concatenate(C[q], 1); np.savez(out / "codes" / f"{name}{'__untrained' if a.untrained else ''}.npz", changed=c.reshape(2, n, len(MOVES), 2, -1), test=np.concatenate(R[q], 1))
    print(f"{len(nets)} networks, {time.time() - t:.0f} s")


def population(draws=200000):
    """Cov(z), Cov(z, u) and the spread of u, from the simulation's own rule: no person of the bank, no picture."""
    import torch, own_variation
    scm, scale, bend = own_variation.scm_settings(); r = np.random.default_rng(407); u = r.normal(size=(draws, scm["n_dims"])); z = np.zeros_like(u)
    for d in range(scm["n_dims"]):
        p = scm["parents"][d]; z[:, d] = own_variation.mechanism(torch.as_tensor(z[:, p]) @ scm["weights"][d].double(), bend).numpy() + scale * u[:, d] if p else u[:, d]
    both = np.cov(z[:, COLS].T, u[:, COLS].T); return both[:7, :7], both[:7, 7:], u[:, COLS].std(0)


def summary(M):
    M = (M + M.T) / 2; w, V = np.linalg.eigh(M); return dict(own=dict(zip(NAMES, np.diag(M).round(4).tolist())), worst=round(float(w[0]), 4), mixture=dict(zip(NAMES, V[:, 0].round(3).tolist())))


def forecast(changed, rest, kept, S, A, sd):
    unit = np.array([STEP[n] if kind == "alone" else 1.0 for kind, n in MOVES]); X = rest - rest.mean(0); m, p = X.shape; C = X.T @ X / (m - 1); C = C + 1e-6 * np.trace(C) / p * np.eye(p); Ci = np.linalg.inv(C) * (m - p - 2) / (m - 1)
    d = (changed[:, :, 0] - changed[:, :, 1]) / unit[None, :, None] * kept[:, :, None] @ np.linalg.cholesky(Ci); k = kept.astype(float); total = d.sum(0); H = (total @ total.T - np.einsum("ijp,ikp->jk", d, d)) / (np.outer(k.sum(0), k.sum(0)) - k.T @ k)      # pairs of different people
    alone = H[:7, :7]; where = [MOVES.index(("follow", n)) if n in CAUSES else j for j, n in enumerate(NAMES)]; own_unit = np.array([1.0 if n in CAUSES else STEP[n] for n in NAMES]); w, V = np.linalg.eigh(S); root = V * np.sqrt(w) @ V.T
    return dict(main=summary(A.T @ alone @ A / np.outer(sd, sd)), exact=summary(H[np.ix_(where, where)] * np.outer(own_unit, own_unit)), simple=summary(root @ alone @ root))


def predict(a):
    out = Path(a.out); kept = np.load(out / "kept.npy"); n = len(kept); known = population(); got = {}
    for f in sorted((out / "codes").glob("*.npz")): z = np.load(f); got[f.stem] = {v: forecast(z["changed"][q].astype(float), z["test"][q, n:].astype(float), kept, *known) for q, v in enumerate(("T1", "FLAIR"))}
    for f in sorted((out / "codes").glob("*.npz")):                                                        # the same from each half of the people, to see how steady it is
        z = np.load(f)
        for q, v in enumerate(("T1", "FLAIR")): got[f.stem][v]["halves"] = [{k: h["main"][k] for k in ("own", "worst")} for h in (forecast(z["changed"][q, t].astype(float), z["test"][q, n:].astype(float), kept[t], *known) for t in (slice(0, n // 2), slice(n // 2, n)))]
    (out / "predictions.json").write_text(json.dumps(got, indent=1)); halves = np.array([[list(h["own"].values()) + [h["worst"]] for h in g[v]["halves"]] for g in got.values() for v in g]); print("two halves of the people differ by", round(float(np.abs(halves[:, 0] - halves[:, 1])[:, :7].mean()), 3), "(own shares, average) and", round(float(np.abs(halves[:, 0] - halves[:, 1])[:, 7].mean()), 3), "(worst mixture)"); print(len(got), "codes predicted; sha256", hashlib.sha256((out / "predictions.json").read_bytes()).hexdigest())


def read(a):
    import causal_bundle, own_directions
    out = Path(a.out); zc = np.load(f"{a.bank}/test_zc.npy").astype(np.float64); own = causal_bundle.own_noise(zc, a.bank, COLS); got = {}
    for f in sorted((out / "codes").glob("*.npz")):
        z = np.load(f)["test"].astype(np.float64); got[f.stem] = {}
        for q, v in enumerate(("T1", "FLAIR")): c, o = own_directions.standardized(z[q]), own_directions.standardized(own); got[f.stem][v] = dict(own={k: round(float(own_directions.explained(c, o[:, [j]])[0][0]), 4) for j, k in enumerate(NAMES)}, worst=round(float(own_directions.explained(c, o)[0][-1]), 4))
    (out / "read.json").write_text(json.dumps(got, indent=1)); print(len(got), "codes read")


LINE = 0.40


def verdict(a):
    """Counts and averages only."""
    out = Path(a.out); P = json.loads((out / "predictions.json").read_text()); R = json.loads((out / "read.json").read_text()); truth = {k: int(v) for k, v in json.loads(Path(a.truth).read_text()).items() if k in P}
    names = sorted(truth); miss = np.array([not truth[k] for k in names]); report = dict(codes=len(names), incomplete=int(miss.sum()), complete=int((~miss).sum())); views = ("T1", "FLAIR")
    ours = np.array([min(R[k][v]["worst"] for v in views) < LINE for k in names]); report["our own reading gives the same verdict as the truth file"] = int((ours == miss).sum())
    for kind in ("main", "exact", "simple"):
        low = np.array([min(P[k][v][kind]["worst"] for v in views) for k in names]); flag = low < LINE; pairs = low[~miss][:, None] - low[miss][None]
        one = np.array([[P[k][v][kind]["own"][n] for n in NAMES] for k in names for v in views]); two = np.array([[R[k][v]["own"][n] for n in NAMES] for k in names for v in views]); w1 = np.array([P[k][v][kind]["worst"] for k in names for v in views]); w2 = np.array([R[k][v]["worst"] for k in names for v in views])
        report[kind] = dict(flagged_of_incomplete=int((flag & miss).sum()), wrongly_flagged_of_complete=int((flag & ~miss).sum()), ranks_right=round(float((pairs > 0).mean()), 3) if pairs.size else None, within_05_of_the_line=int((np.abs(low - LINE) < 0.05).sum()),
            own_share_off_by=dict(zip(NAMES, np.abs(one - two).mean(0).round(3).tolist())), own_share_off_by_mean=round(float(np.abs(one - two).mean()), 3), own_share_off_by_max=round(float(np.abs(one - two).max()), 3), own_share_bias=round(float((one - two).mean()), 3), own_share_r=round(float(np.corrcoef(one.ravel(), two.ravel())[0, 1]), 3),
            own_share_r_within_factor=dict(zip(NAMES, [round(float(np.corrcoef(one[:, j], two[:, j])[0, 1]), 2) for j in range(7)])), worst_off_by=round(float(np.abs(w1 - w2).mean()), 3), worst_bias=round(float((w1 - w2).mean()), 3), worst_r=round(float(np.corrcoef(w1, w2)[0, 1]), 3), names_the_weakest_factor_of_incomplete=round(float((one.argmin(1) == two.argmin(1))[np.repeat(miss, 2)].mean()), 3) if miss.any() else None)
    raw = [k for k in P if k.endswith("__untrained")]; report["untrained networks flagged"] = f"{sum(min(P[k][v]['main']['worst'] for v in views) < LINE for k in raw)} of {len(raw)}"
    n, bad = report["complete"], report["incomplete"]; m = report["main"]; report["PASS"] = bool(m["flagged_of_incomplete"] >= np.ceil(0.8 * bad) and n - m["wrongly_flagged_of_complete"] >= np.ceil(0.8 * n)); (out / "verdict.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("what", choices=("draw", "codes", "predict", "read", "verdict")); p.add_argument("out"); p.add_argument("runs", nargs="*"); p.add_argument("--bank"); p.add_argument("--people", type=int, default=150); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--truth"); p.add_argument("--untrained", action="store_true"); p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=64); p.add_argument("--options", default="{}", help='for dataset(): {"amps": {"burden": 0.5}, "radius": 0.1, "t1_value": 0.4}'); a = p.parse_args(); globals()[a.what](a)
