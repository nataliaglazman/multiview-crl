"""Stage 168: what limits stage 166's parcel blocks (rules in HANDOFF section 6, written 9 Dec about 11:35, before this
code and before any new number). No training; stage 166's runs, logs, exports and score.json are read only.

  E1  was training still improving? per-parcel loss slopes over steps 15,000-20,000; the training records' block reads
      (ridge R2 of the full factor, lower view) at 20,000 minus 10,000.
  E2  where does each entry's content sit? stage 145's C1 readout (kernel R2 of the factor's unique part) from the block,
      the block with its touching parcels' blocks, and the whole 128-unit code, as shares of u.
  E3  the bar at matched width: each parcel's top 8 principal components (unmoved), read the same way.
  E4  how much do a parcel's two views share? CCA of its T1 and FLAIR top 64 components (fitted on training subjects,
      measured on test subjects); k = canonical correlations >= .50; Spearman against block width and final loss.
  E5  the unique parts of lr and brain from all their entry parcels' blocks together, against single blocks.
  Post hoc (from numbers seen before the rules): block share against the components' shift survival; temporal by
  parcel; T166's relative drops; linear against kernel reads.

    python evaluate.py light OUT_JSON                  (E1 and the post hoc part: logs and JSON only)
    python evaluate.py heavy OUT_JSON [--jobs 6]       (E2 to E5 and the linear reads: images, exports, kernel reads)
    python evaluate.py summary LIGHT_JSON HEAVY_JSON [--out TXT]
"""

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
_spec = importlib.util.spec_from_file_location("score166", CAUSAL / "stage166" / "score.py")
S6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S6)  # puts stages 137, 96, 145, 165 and the stage folder's root on sys.path
G = S6.G
D = S6.D
SEEDS = (166, 167, 168, 169, 170)
RUN = "ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100_s{}"
EXPORTS = CAUSAL / "stage166" / "exports"
SCORE = CAUSAL / "stage166" / "score.json"
VIEWS = S6.VIEWS
SHARE = S6.COVERAGE  # .70
E1_FALLING, E1_RISING, E1_FLAT = -0.05, 0.03, 0.01
E4_YES, E4_NO, CANON = 0.50, 0.20, 0.50


def export(seed, kind):
    return EXPORTS / f"geo16_s{seed}_{kind}.npz"


def entries():
    return S6.entries(json.loads(S6.STEP_A.read_text()))


def u_lower(step_a, c, f):
    return min(step_a["regions"][c][v]["unique"][f] for v in VIEWS)


# ---------------------------------------------------------------- E1: training dynamics

LOSS_LINE = re.compile(r"^step\s+(\d+)\s+(g\d\d .*?)\s+mean\s+([\d.]+)\s+[\d.]+s/step")


def log_losses(seed):
    """{parcel: [(step, loss)]} from the run's 50-step loss lines."""
    out = {}
    for line in (D / "logs" / f"{RUN.format(seed)}.log").read_text().splitlines():
        m = LOSS_LINE.match(line)
        if not m:
            continue
        step, parts = int(m.group(1)), m.group(2).split()
        for c, v in zip(parts[::2], parts[1::2]):
            out.setdefault(c, []).append((step, float(v)))
        out.setdefault("mean", []).append((step, float(m.group(3))))
    return out


def slope(points, lo=15000, hi=20000):
    """Least-squares slope per 1,000 steps over [lo, hi]."""
    pts = np.array([(s, v) for s, v in points if lo <= s <= hi], float)
    return float(np.polyfit(pts[:, 0] / 1000, pts[:, 1], 1)[0])


def records(seed):
    return json.loads((D / "runs" / RUN.format(seed) / "report.json").read_text())["history"]


def record_read(rec, block, factor):
    return min(rec["test"][v][block][factor] for v in ("t1", "flair"))


def light(out):
    from scipy.stats import spearmanr

    step_a = json.loads(S6.STEP_A.read_text())
    ents = entries()
    score = json.loads(SCORE.read_text())
    res = {"entries": [S6.key(c, f) for c, f in ents]}
    # E1 loss
    losses = {s: log_losses(s) for s in SEEDS}
    parcels = [c for c in losses[SEEDS[0]] if c != "mean"]
    res["loss_slope"] = {c: float(np.median([slope(losses[s][c]) for s in SEEDS])) for c in parcels + ["mean"]}
    res["loss_final"] = {c: float(np.median([losses[s][c][-1][1] for s in SEEDS])) for c in parcels + ["mean"]}
    res["loss_at"] = {c: {str(k): float(np.median([dict(losses[s][c])[k] for s in SEEDS]))
                          for k in (2000, 5000, 10000, 15000, 20000)} for c in parcels + ["mean"]}
    # E1 reads from the training records (ridge, full factor, lower view)
    recs = {s: {r["step"]: r for r in records(s)} for s in SEEDS}
    steps = sorted(recs[SEEDS[0]])
    traj = {}
    for c, f in ents:
        traj[S6.key(c, f)] = {str(k): float(np.median([record_read(recs[s][k], c, f) for s in SEEDS])) for k in steps}
    whole = {f: {str(k): float(np.median([record_read(recs[s][k], "all", f) for s in SEEDS])) for k in steps}
             for f in G.NAMES}
    res["record_reads"] = traj
    res["record_reads_all"] = whole
    diffs = [float(np.median([record_read(recs[s][20000], c, f) - record_read(recs[s][10000], c, f) for s in SEEDS]))
             for c, f in ents]
    res["read_rise_10k_20k"] = dict(zip(res["entries"], diffs))
    res["read_rise_median"] = float(np.median(diffs))
    res["read_rise_all"] = {f: whole[f]["20000"] - whole[f]["10000"] for f in G.NAMES}
    res["cross_view_r"] = {c: {str(k): float(np.median([recs[s][k]["test"]["cross_view_r"][c] for s in SEEDS]))
                               for k in steps} for c in parcels}
    # post hoc: block share of u against the components' shift survival
    comp = score["components"]
    share, survive = {}, {}
    for c, f in ents:
        k = S6.key(c, f)
        u = u_lower(step_a, c, f)
        share[k] = float(np.median([S6.lower(r["reads"]["trained"], k) for r in score["runs"].values()])) / u
        survive[k] = S6.lower(comp["moved"], k) / S6.lower(comp["unmoved"], k)
    rho = spearmanr([share[k] for k in share], [survive[k] for k in share])
    res["posthoc_share"] = share
    res["posthoc_survival"] = survive
    res["posthoc_rho_share_survival"] = float(rho.correlation)
    by_factor = {}
    for k in share:
        by_factor.setdefault(k.split("|")[1], []).append(k)
    res["posthoc_rho_by_factor"] = {
        f: float(spearmanr([share[k] for k in ks], [survive[k] for k in ks]).correlation) if len(ks) >= 5 else None
        for f, ks in by_factor.items()}
    # post hoc: T166 relative drops on entries both sides read at >= .30 unmoved
    block_un = {k: float(np.median([S6.lower(r["reads"]["trained"], k) for r in score["runs"].values()])) for k in share}
    block_mv = {k: float(np.median([S6.lower(r["reads"]["moved"], k) for r in score["runs"].values()])) for k in share}
    both = [k for k in share if block_un[k] >= 0.30 and S6.lower(comp["unmoved"], k) >= 0.30]
    res["posthoc_relative_drop"] = {
        "entries": len(both),
        "blocks": float(np.median([(block_un[k] - block_mv[k]) / block_un[k] for k in both])) if both else None,
        "components": float(np.median([(S6.lower(comp["unmoved"], k) - S6.lower(comp["moved"], k))
                                       / S6.lower(comp["unmoved"], k) for k in both])) if both else None,
    }
    # block widths per parcel (for E4), from stage 166's described part
    res["width"] = {c: float(np.median([r["described"]["trained"]["width"][v][c] for r in score["runs"].values()
                                        for v in VIEWS])) for c in parcels}
    res["width_floor"] = {c: float(np.median([r["described"]["floor"]["width"][v][c] for r in score["runs"].values()
                                              for v in VIEWS])) for c in parcels}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------- E2-E5: reads

def ridge_r2(features, target, seed=0):
    """A linear twin of crop_gate.kernel_r2: the same standardizing and outer folds, RidgeCV inside."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict

    target = G.standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), G.standardized(features), target, cv=folds)
    return float(1 - np.mean((target - pred) ** 2) / target.var())


def neighbours(labels):
    """Each parcel's touching parcels: 6-connected, after a 1-voxel dilation."""
    from scipy import ndimage

    out = {}
    for i in range(int(labels.max()) + 1):
        grown = ndimage.binary_dilation(labels == i, structure=ndimage.generate_binary_structure(3, 1))
        out[f"g{i:02d}"] = sorted(f"g{j:02d}" for j in np.unique(labels[grown & (labels != i) & (labels >= 0)]))
    return out


def view_components(view, masks):
    """Per parcel, unmoved: the top 64 components of training and test subjects (fitted on training) and the top 8 of
    test subjects. Stage 165's components() on S6.gather_all's voxels, as stage 166's scorer does."""
    import crop_readout as R

    key_ = G.VIEWS[view]
    train = np.load(G.BANK / f"train_{key_}.npy", mmap_mode="r")
    held = np.load(G.BANK / f"test_{key_}.npy", mmap_mode="r")
    x_tr = S6.gather_all(train, np.zeros((len(train), 3), int), masks)
    x_he = S6.gather_all(held, np.zeros((len(held), 3), int), masks)
    out = {}
    for c in masks:
        out[c] = {"train64": R.components(x_tr[c], x_tr[c], 64), "test64": R.components(x_tr[c], x_he[c], 64),
                  "test8": R.components(x_tr[c], x_he[c], 8)}
    return view, out


def canonical_test(a_tr, b_tr, a_te, b_te, ridge=1e-6):
    """Canonical correlations fitted on training rows, measured on test rows (one per canonical pair)."""
    def whiten(x):
        x = x - x.mean(0)
        cov = x.T @ x / len(x) + ridge * np.eye(x.shape[1])
        vals, vecs = np.linalg.eigh(cov)
        return vecs @ np.diag(vals ** -0.5) @ vecs.T

    ma, mb = a_tr.mean(0), b_tr.mean(0)
    wa, wb = whiten(a_tr), whiten(b_tr)
    cross = ((a_tr - ma) @ wa).T @ ((b_tr - mb) @ wb) / len(a_tr)
    ua, s, vbt = np.linalg.svd(cross)
    pa, pb = wa @ ua, wb @ vbt.T
    ta, tb = (a_te - ma) @ pa, (b_te - mb) @ pb
    test = [float(np.corrcoef(ta[:, i], tb[:, i])[0, 1]) for i in range(len(s))]
    return [float(x) for x in s], test


def read_task(kind, key_, view, features, target):
    """kind 'linear|SEED' reads with ridge_r2; every other kind with stage 145's C1 readout (crop_gate.kernel_r2)."""
    return kind, key_, view, (ridge_r2(features, target) if kind.startswith("linear") else G.kernel_r2(features, target))


def heavy(out, jobs=6):
    from joblib import Parallel, delayed

    import factor_map as F

    ents = entries()
    z = F.factors("test")
    unique = np.load(S6.TARGETS)["unique"]
    with np.load(S6.PARCELS) as m:
        labels = m["geometric"]
    names = [f"g{i:02d}" for i in range(int(labels.max()) + 1)]
    masks = {c: labels == int(c[1:]) for c in names}
    near = neighbours(labels)
    comps = dict(Parallel(n_jobs=2, backend="loky")(delayed(view_components)(v, masks) for v in VIEWS))
    # E4: CCA per parcel between views
    cca = {}
    for c in names:
        fit, test = canonical_test(comps["T1"][c]["train64"], comps["FLAIR"][c]["train64"],
                                   comps["T1"][c]["test64"], comps["FLAIR"][c]["test64"])
        cca[c] = {"train": fit, "test": test, "k": int(sum(x >= CANON for x in test))}
    # reads
    codes = {s: S6.load_blocks(export(s, "trained"), z) for s in SEEDS}
    tasks = []
    for s in SEEDS:
        meta, code = codes[s]
        blocks = meta["blocks"]
        for c, f in ents:
            j = G.NAMES.index(f)
            group = [c] + near[c]
            for v in VIEWS:
                cols = np.concatenate([np.arange(*blocks[b]) for b in group])
                tasks.append((f"near|{s}", S6.key(c, f), v, code[v][:, cols], unique[:, j]))
                tasks.append((f"linear|{s}", S6.key(c, f), v, code[v][:, slice(*blocks[c])], unique[:, j]))
        for f in G.NAMES:
            j = G.NAMES.index(f)
            for v in VIEWS:
                tasks.append((f"whole|{s}", f, v, code[v], unique[:, j]))
        for f in ("lr", "brain"):
            j = G.NAMES.index(f)
            group = sorted({c for c, g in ents if g == f})
            cols = np.concatenate([np.arange(*blocks[b]) for b in group])
            for v in VIEWS:
                tasks.append((f"together|{s}", f, v, code[v][:, cols], unique[:, j]))
    for c, f in ents:
        j = G.NAMES.index(f)
        for v in VIEWS:
            tasks.append(("pc8", S6.key(c, f), v, comps[v][c]["test8"], unique[:, j]))
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(read_task)(kind, k, v, x, y) for kind, k, v, x, y in tasks)
    reads = {}
    for kind, k, v, r in rows:
        reads.setdefault(kind, {}).setdefault(k, {})[v] = r
    res = {"neighbours": near, "cca": cca, "reads": reads}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------- summary

def lower(d):
    return min(d[v] for v in VIEWS)


def summary(light_path, heavy_path, out=None):
    from scipy.stats import spearmanr

    L = json.loads(Path(light_path).read_text())
    H = json.loads(Path(heavy_path).read_text()) if heavy_path and Path(heavy_path).exists() else None
    step_a = json.loads(S6.STEP_A.read_text())
    score = json.loads(SCORE.read_text())
    ents = [tuple(k.split("|")) for k in L["entries"]]
    lines = ["== Stage 168: what limits stage 166's parcel blocks (no training; 5 runs, seeds 166-170, 57 entries)"]
    # E1
    falling = {c: v for c, v in L["loss_slope"].items() if c != "mean"}
    flat = [c for c, v in falling.items() if v > E1_FALLING]
    lines.append("\n-- E1: was training still improving?")
    lines.append("  loss slope over steps 15,000-20,000 per 1,000 steps (median over seeds): " + " ".join(
        f"{c} {v:+.3f}" for c, v in falling.items()) + f" | mean {L['loss_slope']['mean']:+.3f}")
    lines.append("  " + ("the loss was still falling everywhere" if not flat else f"levelling off: {', '.join(flat)}"))
    lines.append("  mean loss at 2k/5k/10k/15k/20k: " + " ".join(f"{v:.2f}" for v in L["loss_at"]["mean"].values())
                 + "; g09: " + " ".join(f"{v:.2f}" for v in L["loss_at"]["g09"].values()))
    med = L["read_rise_median"]
    verdict = ("the reads were still rising" if med >= E1_RISING else
               "the reads were flat while the loss fell" if med <= E1_FLAT else "unresolved")
    lines.append(f"  record reads (ridge, full factor, lower view), 20k minus 10k, median over the 57 entries: "
                 f"{med:+.3f}: {verdict}")
    rise = L["read_rise_10k_20k"]
    for f in G.NAMES:
        ks = [k for k in rise if k.split("|")[1] == f]
        if ks:
            lines.append(f"    {f:10s} entries {len(ks):2d}: median rise {np.median([rise[k] for k in ks]):+.3f}; "
                         f"whole code {L['read_rise_all'][f]:+.3f} (at 20k: {L['record_reads_all'][f]['20000']:.2f})")
    lines.append("  g09 cross-view r by record: " + " ".join(f"{v:.2f}" for v in L["cross_view_r"]["g09"].values()))
    if H:
        reads = H["reads"]
        lines.append("\n-- E2: where does each entry's content sit? (kernel R2 of the unique part, lower view, median "
                     "over seeds, as a share of u)")
        rows, elsewhere, absent, held_block = [], 0, 0, 0
        for c, f in ents:
            k = S6.key(c, f)
            u = u_lower(step_a, c, f)
            blk = np.median([S6.lower(r["reads"]["trained"], k) for r in score["runs"].values()])
            nr = np.median([lower(reads[f"near|{s}"][k]) for s in SEEDS])
            wh = np.median([lower(reads[f"whole|{s}"][f]) for s in SEEDS])
            held_block += blk >= SHARE * u
            if wh >= SHARE * u and blk < SHARE * u:
                elsewhere += 1
            if wh < SHARE * u:
                absent += 1
            rows.append((k, u, blk / u, nr / u, wh / u))
        lines.append(f"  entries held by the block {held_block}; elsewhere in the code {elsewhere}; not in the code "
                     f"{absent} (of {len(ents)})")
        for f in G.NAMES:
            sel = [r for r in rows if r[0].split("|")[1] == f]
            if sel:
                lines.append(f"    {f:10s} {len(sel):2d} entries: block {np.median([r[2] for r in sel]):.2f}, with "
                             f"neighbours {np.median([r[3] for r in sel]):.2f}, whole code "
                             f"{np.median([r[4] for r in sel]):.2f} of u")
        for k in ("g09|burden", "g09|ventricle", "g10|burden"):
            r = next(x for x in rows if x[0] == k)
            lines.append(f"    {k:14s} u {r[1]:.2f}: block {r[2]:.2f}, with neighbours {r[3]:.2f}, whole {r[4]:.2f}")
        lines.append("\n-- E3: the bar at matched width (each parcel's top 8 components, unmoved)")
        pc8 = reads["pc8"]
        ratio8 = [lower(pc8[S6.key(c, f)]) / u_lower(step_a, c, f) for c, f in ents]
        lines.append(f"  the 8 components read a median {np.median(ratio8):.2f} of u (64 components: 1.00 by "
                     f"construction)")
        held8 = []
        for s, r in score["runs"].items():
            n = sum(all(r["reads"]["trained"][S6.key(c, f)][v] >= SHARE * pc8[S6.key(c, f)][v] for v in VIEWS)
                    for c, f in ents)
            held8.append(n)
        shares8 = [np.median([S6.lower(r["reads"]["trained"], S6.key(c, f)) for r in score["runs"].values()])
                   / lower(pc8[S6.key(c, f)]) for c, f in ents if lower(pc8[S6.key(c, f)]) >= 0.10]
        lines.append(f"  entries held against the 8-component bar, by seed: {' '.join(map(str, held8))} (against the "
                     f"64: {' '.join(str(r['held_n']) for r in score['runs'].values())}); blocks read a median "
                     f"{np.median(shares8):.2f} of the 8 components ({len(shares8)} entries where those read >= .10)")
        lines.append("\n-- E4: how much do a parcel's two views share? (CCA, top 64 components per view, fitted on "
                     "training subjects, measured on test subjects)")
        names = list(H["cca"])
        k = [H["cca"][c]["k"] for c in names]
        width = [L["width"][c] for c in names]
        loss = [L["loss_final"][c] for c in names]
        rw = spearmanr(k, width).correlation
        rl = spearmanr(k, loss).correlation
        def e4(rho, sign):
            if sign * rho >= E4_YES:
                return "the shared signal predicts the block"
            if abs(rho) < E4_NO:
                return "it does not"
            return "unresolved"
        lines.append("  k (test canonical correlations >= .50): " + " ".join(f"{c} {x}" for c, x in zip(names, k)))
        lines.append("  first five test canonical correlations, g09: " + " ".join(
            f"{x:.2f}" for x in H["cca"]["g09"]["test"][:5]) + "; median parcel: " + " ".join(
            f"{np.median([H['cca'][c]['test'][i] for c in names]):.2f}" for i in range(5)))
        lines.append(f"  Spearman k vs block width {rw:+.2f}: {e4(rw, 1)}; k vs final loss {rl:+.2f}: {e4(rl, -1)}")
        lines.append("  block width (TwoNN, median): " + " ".join(f"{c} {L['width'][c]:.1f}" for c in names)
                     + f" | floor median {np.median(list(L['width_floor'].values())):.1f}")
        lines.append("\n-- E5: global factors from all their entry parcels' blocks together (lower view, median over seeds)")
        for f in ("lr", "brain"):
            together = np.median([lower(reads[f"together|{s}"][f]) for s in SEEDS])
            single = np.median([np.median([S6.lower(r["reads"]["trained"], S6.key(c, g)) for c, g in ents if g == f])
                                for r in score["runs"].values()])
            whole = np.median([lower(reads[f"whole|{s}"][f]) for s in SEEDS])
            lines.append(f"  {f:6s}: together {together:.2f}; the median single block {single:.2f}; the whole code "
                         f"{whole:.2f}")
        lin = [np.median([lower(reads[f"linear|{s}"][S6.key(c, f)]) for s in SEEDS]) for c, f in ents]
        ker = [np.median([S6.lower(r["reads"]["trained"], S6.key(c, f)) for r in score["runs"].values()]) for c, f in ents]
        lines.append(f"\n-- post hoc: linear against kernel reads from the blocks: median {np.median(lin):.2f} against "
                     f"{np.median(ker):.2f}; kernel minus linear median {np.median(np.subtract(ker, lin)):+.2f}")
    lines.append(f"\n-- post hoc: block share of u against the components' shift survival, Spearman over the 57 "
                 f"entries {L['posthoc_rho_share_survival']:+.2f}; by factor: " + " ".join(
                     f"{f} {v:+.2f}" for f, v in L["posthoc_rho_by_factor"].items() if v is not None))
    sh, sv = L["posthoc_share"], L["posthoc_survival"]
    lines.append("  temporal: " + " ".join(f"{k.split('|')[0]} share {sh[k]:.2f} survival {sv[k]:.2f}"
                                           for k in sh if k.endswith("|temporal")))
    rd = L["posthoc_relative_drop"]
    lines.append(f"  T166 relative drop on the {rd['entries']} entries both read at >= .30: blocks {rd['blocks']:.2f}, "
                 f"components {rd['components']:.2f} of their unmoved reads")
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("light")
    a.add_argument("out")
    b = sub.add_parser("heavy")
    b.add_argument("out")
    b.add_argument("--jobs", type=int, default=6)
    c = sub.add_parser("summary")
    c.add_argument("light")
    c.add_argument("heavy", nargs="?")
    c.add_argument("--out")
    x = p.parse_args(argv)
    if x.cmd == "light":
        light(x.out)
    elif x.cmd == "heavy":
        heavy(x.out, x.jobs)
    else:
        summary(x.light, x.heavy, x.out)


if __name__ == "__main__":
    sys.exit(main())
