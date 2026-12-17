"""Stage 245 (rules in causal/stage245/NOTES.md, written 17 Dec 08:15 before any code or result): what do ADNI's 1 mm
boxes hold that the 2 mm boxes do not, T1 and FLAIR?

Each 1 mm box (stage 243's: stage 212's GEO256 boxes on the 1 mm bank's grid) is split per person into its 2 mm part
(each 2 mm voxel's eight 1 mm voxels replaced by their mean) and its 1 mm-only part (the rest; it sums to zero inside
every 2 mm voxel). The parts' person-to-person variances add up to the image's.
A. averages over the bank's training subjects (mean 1 mm and 2 mm; SD of the image, its 2 mm part and its 1 mm-only
   part), coronal slices through the anchor boxes -> avg245.npz (comes back);
B. one person (the first test subject in bank order) on the same slices -> one_person/one_person.png (stays here);
C. per box and scan (training subjects): f, the 1 mm-only share of the variance; the shares of the 2 mm part and of
   the 1 mm-only part that the 1 mm box's top 64 components carry; the 2 mm part's own top 64 share; the 1 mm-only
   part's own top 64 share beside white noise's;
D. the 1 mm-only part read alone (stage 235's corrected readout, 1,019 subjects): best box per group and the anchor
   boxes; the anchor boxes' 2 mm parts read alone;
E. sharpness by direction: each axis's share of the neighbour differences, per person, as quantiles and a histogram.
R245: per scan, MTL and DGM: the 1 mm-only part "carries size information" if its best-box read is >= .035.
Gates: G1 the full 1 mm anchor reads reproduce stage 243's within .002; G2 stage 243's report is not stopped and its
offsets are the banks', same subjects in both banks, every 2 mm voxel's eight 1 mm voxels in the domain and in one box;
G3 the split adds up in every box (relative 1e-6).

Reused unchanged: stage 243's to_1mm, subject_rows and box_rows; stage 235's Layout, read_both and family; stage 223's
masked_voxels; stage 212's parcel_names; stage 190's grid_offsets, same_subjects and bank_start; stage 179's
subjects_156; stage 156's region_adni.

    python score245.py OUT_DIR --bank BANK96 --bank1 BANK192 --work WORK --parcels PARCELS212.NPZ --rep243 S243.json
        [--exports156 ... --ae96 ... --ae96-untrained ... --floors ... --stage150 ... --manifest ... --anchors ...
        --freesurfer ...] [--anchor-boxes A,B,C] [--jobs 30] [--subjects-from-bank]
    python score245.py rules OUT_DIR/score.json [--summary TXT]

score.json and avg245.npz hold aggregates over subjects only; one_person/ holds one person's slices and stays where it
is written.
"""

import argparse
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

STAGE = 245
GROUPS = ("VENT", "MTL", "DGM")
RULE_GROUPS = ("MTL", "DGM")
VIEWS = {"T1": "t1", "FLAIR": "flair"}
MARGIN = 0.035
READ_TOL = 0.002
ADD_TOL = 1e-6
SET = "GEO256"
ANCHORS = ("GEO256_214", "GEO256_028", "GEO256_121")
K64 = 64
BATCH = 60
CHUNK = 48  # subjects per chunk in the whole-domain passes
AXES = ("left-right", "back-front", "down-up")
HIST_BINS = np.linspace(0, 1, 21)
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


# --- the split ---------------------------------------------------------------------------------------------------


def cells(domain, labels, offsets):
    """The 1 mm domain (domain1), each 1 mm domain voxel's 2 mm voxel (cell1, in domain1's C order), its box (flat1),
    each 2 mm domain voxel's box (flat2), and the box map on the 1 mm grid. ValueError when a 2 mm voxel does not have
    its eight 1 mm voxels in the domain and in its box (G2)."""
    import score243 as S43

    cell2 = np.full(domain.shape, -1, np.int32)
    cell2[domain] = np.arange(int(domain.sum()), dtype=np.int32)
    labels1 = S43.to_1mm(np.where(domain, labels, -1), offsets, -1)
    domain1 = S43.to_1mm(domain, offsets, False)
    cell1 = S43.to_1mm(cell2, offsets, -1)[domain1]
    flat1, flat2 = labels1[domain1], labels[domain]
    if (cell1 < 0).any():
        raise ValueError("a 1 mm domain voxel has no 2 mm voxel")
    if not (np.bincount(cell1, minlength=len(flat2)) == 8).all():
        raise ValueError("a 2 mm voxel does not have exactly eight 1 mm voxels in the domain")
    if not np.array_equal(flat2[cell1], flat1):
        raise ValueError("a 2 mm voxel's 1 mm voxels lie in another box")
    return domain1, cell1, flat1, flat2, labels1


def by_cell(cols, cell1):
    """A box's 1 mm columns ordered so that each 2 mm voxel's eight are consecutive."""
    return cols[np.argsort(cell1[cols], kind="stable")]


def split_parts(x):
    """x (n, 8m), columns in by_cell order -> (the 2 mm part, one value per 2 mm voxel (n, m); the 1 mm-only part
    (n, 8m))."""
    n, p = x.shape
    coarse = x.reshape(n, p // 8, 8).mean(2)
    return coarse, x - np.repeat(coarse, 8, axis=1)


def top(xc, k=K64):
    """Centred rows xc (n, p): the top k components' orthonormal basis (p, k) and every eigenvalue (descending)."""
    vals, vecs = np.linalg.eigh(xc @ xc.T)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 0)
    basis = xc.T @ vecs[:, order[:k]] / np.sqrt(np.maximum(vals[:k], 1e-300))
    return basis, vals


def own_share(xc, k=K64):
    vals = np.maximum(np.linalg.eigvalsh(xc @ xc.T), 0)
    return float(np.sort(vals)[::-1][:k].sum() / vals.sum()) if vals.sum() > 0 else None


def box_shares(name, x, seed, k=K64):
    """One box and scan, training rows x (n, 8m) in by_cell order: f, the shares of the 2 mm and the 1 mm-only part in
    the box's top k components, the 2 mm part's and the 1 mm-only part's own top k shares, white noise's own top k
    share of its 1 mm-only part (same n and size), and the split's adding-up error."""
    x = np.asarray(x, np.float64)
    xc = x - x.mean(0)
    coarse, fine = split_parts(xc)
    n, p = xc.shape
    tot, vc, vf = float((xc ** 2).sum()), 8 * float((coarse ** 2).sum()), float((fine ** 2).sum())
    basis, vals = top(xc, k)
    cb = coarse @ basis.reshape(p // 8, 8, k).sum(1)
    fb = fine @ basis
    noise = np.random.default_rng(seed).standard_normal((n, p))
    _, noise_fine = split_parts(noise - noise.mean(0))
    return {"name": name, "voxels_1mm": int(p), "f": vf / tot if tot > 0 else None,
            "kept_total": float(vals[:k].sum() / tot) if tot > 0 else None,
            "kept_coarse": float((cb ** 2).sum() / vc) if vc > 0 else None,
            "kept_fine": float((fb ** 2).sum() / vf) if vf > 0 else None,
            "own_coarse": own_share(coarse, k), "own_fine": own_share(fine, k),
            "noise_own_fine": own_share(noise_fine, k), "add_error": abs(tot - vc - vf) / tot if tot > 0 else 0.0}


# --- whole-domain passes (A, B, E) ------------------------------------------------------------------------------------


def domain_pass(train, cell1, pairs):
    """Over the training rows: per 1 mm voxel the mean, the SD of the image, of its 2 mm part and of its 1 mm-only part
    (domain1 order); per person each axis's mean squared neighbour difference."""
    order = np.argsort(cell1, kind="stable")
    m = len(order) // 8
    s = {k: np.zeros(len(order)) for k in ("x", "xx", "f", "ff")}
    s.update({k: np.zeros(m) for k in ("c", "cc")})
    sharp = []
    n = len(train)
    for i in range(0, n, CHUNK):
        x = np.asarray(train[i:i + CHUNK], np.float64)
        xs = x[:, order]
        coarse, fine = split_parts(xs)
        s["x"] += xs.sum(0)
        s["xx"] += (xs ** 2).sum(0)
        s["c"] += coarse.sum(0)
        s["cc"] += (coarse ** 2).sum(0)
        s["f"] += fine.sum(0)
        s["ff"] += (fine ** 2).sum(0)
        sharp.append(np.stack([((x[:, b] - x[:, a]) ** 2).mean(1) for a, b in pairs], 1))
    sd = lambda a, aa: np.sqrt(np.maximum(aa / n - (a / n) ** 2, 0))  # noqa: E731
    out = {"mean_1mm": s["x"] / n, "mean_2mm": np.repeat(s["c"] / n, 8), "sd_1mm": sd(s["x"], s["xx"]),
           "sd_2mm": np.repeat(sd(s["c"], s["cc"]), 8), "sd_fine": sd(s["f"], s["ff"])}
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return {k: v[back] for k, v in out.items()}, np.concatenate(sharp)


def neighbour_pairs(domain1):
    """Per axis, the domain1-order positions (a, b) of neighbouring 1 mm voxels both in the domain."""
    idx = np.full(domain1.shape, -1, np.int64)
    idx[domain1] = np.arange(int(domain1.sum()))
    pairs = []
    for ax in range(3):
        a = np.take(idx, range(0, idx.shape[ax] - 1), axis=ax)
        b = np.take(idx, range(1, idx.shape[ax]), axis=ax)
        ok = (a >= 0) & (b >= 0)
        pairs.append((a[ok], b[ok]))
    return pairs


def sharpness(per_person):
    share = per_person / per_person.sum(1, keepdims=True)
    return {"mean_squared_difference": dict(zip(AXES, per_person.mean(0).tolist())),
            "share_quantiles": {ax: dict(zip([str(q) for q in QUANTILES], np.quantile(share[:, i], QUANTILES).tolist()))
                                for i, ax in enumerate(AXES)},
            "share_histogram": {"edges": HIST_BINS.tolist(),
                                **{ax: np.histogram(share[:, i], HIST_BINS)[0].tolist() for i, ax in enumerate(AXES)}}}


def volume(values, domain1):
    v = np.zeros(domain1.shape, np.float32)
    v[domain1] = values
    return v


def coronal(vol, y):
    """The display slice: coronal plane y, superior up, the subject's left on the left (RAS bank)."""
    return np.rot90(np.take(vol, y, axis=1))


def slice_index(labels1, v):
    return int(round(np.argwhere(labels1 == v)[:, 1].mean()))


def y_mm(bank1, y):
    import score190 as S90

    meta = json.loads((Path(bank1) / "bank_meta.json").read_text())
    n = meta["input_grid"]["shape"][1]
    aff = np.array(meta["input_grid"]["affine"])
    return float(aff[1, 1] * (y + S90.bank_start(n, 1, meta["res"])) + aff[1, 3])


# --- B: one person's PNG, written without matplotlib -----------------------------------------------------------------


def write_png(path, rgb):
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def grey(img, vmax):
    g = np.clip(img / vmax, 0, 1) * 255 if vmax > 0 else np.zeros(img.shape)
    return np.repeat(g[..., None], 3, axis=2)


def diverging(img, lim):
    v = np.clip(img / lim, -1, 1) if lim > 0 else np.zeros(img.shape)
    out = np.full(img.shape + (3,), 255.0)
    pos, neg = v > 0, v < 0
    out[pos, 1] = out[pos, 2] = 255 * (1 - v[pos])
    out[neg, 0] = out[neg, 1] = 255 * (1 + v[neg])
    return out


def edge(m):
    e = np.zeros(m.shape, bool)
    e[:-1] |= m[:-1] != m[1:]
    e[1:] |= m[1:] != m[:-1]
    e[:, :-1] |= m[:, :-1] != m[:, 1:]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    return e & m


def fit(panel, size):
    """Nearest-neighbour enlargement by a whole factor, centred on a size x size white square."""
    h, w = panel.shape[:2]
    f = max(1, size // max(h, w))
    panel = panel.repeat(f, 0).repeat(f, 1)[:size, :size]
    out = np.full((size, size, 3), 255.0)
    h, w = panel.shape[:2]
    out[(size - h) // 2:(size - h) // 2 + h, (size - w) // 2:(size - w) // 2 + w] = panel
    return out


def person_png(path, scans, labels1, domain1, cell1, anchors, named, pad=8, gap=4):
    """Rows: each anchor box x scan; columns: the whole slice at 1 mm, then the box at 1 mm, its 2 mm part and its
    1 mm-only part (zoomed). Box outline orange (dark on the last column)."""
    order = np.argsort(cell1, kind="stable")
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    rows, key = [], []
    size = domain1.shape[0]
    for c in anchors:
        y = slice_index(labels1, named[c])
        m = coronal(labels1 == named[c], y)
        ys, xs = np.where(m)
        y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
        for view, row in scans.items():
            coarse, fine = split_parts(row[order][None].astype(np.float64))
            parts = {"1mm": row, "2mm": np.repeat(coarse[0], 8)[back], "fine": fine[0][back]}
            sl = {k: coronal(volume(v, domain1), y) for k, v in parts.items()}
            vmax = float(np.percentile(row[row > 0], 99.5)) if (row > 0).any() else 1.0
            zoom = lambda a: a[y0:y1, x0:x1]  # noqa: E731
            lim = float(np.percentile(np.abs(zoom(sl["fine"])[zoom(m)]), 99)) if zoom(m).any() else 1.0
            panels = [grey(sl["1mm"], vmax), grey(zoom(sl["1mm"]), vmax), grey(zoom(sl["2mm"]), vmax),
                      diverging(zoom(sl["fine"]), lim)]
            masks = [m, zoom(m), zoom(m), zoom(m)]
            for p, mk, colour in zip(panels, masks, ((255, 165, 0),) * 3 + ((60, 60, 60),)):
                p[edge(mk)] = colour
            tiles = [fit(p, size) for p in panels]
            rows.append(np.concatenate(sum([[t, np.full((size, gap, 3), 255.0)] for t in tiles], [])[:-1], axis=1))
            key.append(f"row {len(rows)}: {c} {view}, coronal slice {y}; grey 0 to {vmax:.4g}; 1 mm-only part "
                       f"+-{lim:.4g} (red above its 2 mm voxel's mean, blue below)")
    sep = np.full((gap, rows[0].shape[1], 3), 255.0)
    write_png(path, np.concatenate(sum([[r, sep] for r in rows], [])[:-1], axis=0))
    return key


# --- the job ---------------------------------------------------------------------------------------------------------


def score(out_dir, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score190 as S90
    import score212 as SC2
    import score223 as SC3
    import score235 as S35
    import score243 as S43

    out_dir = Path(out_dir)
    out = out_dir / "score.json"
    report = {"stage": STAGE, "margin": MARGIN}
    t_start = time.time()

    def save():
        report["seconds"] = round(time.time() - t_start)
        out.write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t_start:.0f} s)", flush=True)

    rep243 = json.loads(Path(a.rep243).read_text())
    if "stopped" in rep243:
        stop("G2: stage 243's score.json is a stopped report")
    anchors = tuple(a.anchor_boxes.split(",")) if a.anchor_boxes else ANCHORS
    try:
        published = {(view, c): rep243["anchors"]["corrected"][f"{view}_1mm|{c}"] for view in VIEWS for c in anchors}
        published2 = {(view, c): rep243["anchors"]["corrected"][f"{view}_2mm|{c}"] for view in VIEWS for c in anchors}
    except KeyError as e:
        stop(f"G1: stage 243's report lacks an anchor read ({e})")

    # G2: banks, offsets, cells
    if not S90.same_subjects(a.bank1, a.bank):
        stop("G2: the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = S90.grid_offsets(a.bank1, a.bank)
    if list(offsets) != rep243.get("offsets"):
        stop(f"G2: the banks' offsets {list(offsets)} are not stage 243's {rep243.get('offsets')}")
    report["offsets"] = list(offsets)
    parcels = np.load(a.parcels)
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(SET, labels)
    missing = [c for c in anchors if c not in named]
    if missing:
        stop(f"anchor boxes not among the boxes: {missing}")
    try:
        domain1, cell1, flat1, flat2, labels1 = cells(domain, labels, offsets)
    except ValueError as e:
        stop(f"G2: {e}")
    report["cells"] = {"two_mm": int(domain.sum()), "one_mm": int(domain1.sum()), "boxes": len(named)}
    save()
    note(f"G2 passes: same subjects, offsets {list(offsets)}, {int(domain.sum())} 2 mm voxels each with eight 1 mm "
         "voxels in its box")

    # subjects and targets, as stage 243
    z, _, _, _ = R.load_work(Path(a.work))
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only
        subjects, z_re = np.array(list(R.bank_index(a.bank))), z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"G2: stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    report["subjects"] = int(len(subjects))
    unique = R.unique_parts(z, groups, a.jobs)
    import core235 as K

    lay = S35.Layout(z, unique, groups, K.outer_splits(len(z)))
    where = R.bank_index(a.bank)
    picks = S43.subject_rows(where, subjects)
    note(f"{len(subjects)} subjects; honest residuals built")

    def read_many(tasks):
        res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(S35.read_both)(name, tr, rows, lay.targets, lay.u, lay.honest, lay.splits)
            for name, tr, rows in tasks)
        bad = [r["name"] for r in res if not r["finite"]]
        if bad:
            stop(f"not finite: {bad[:5]}")
        return {r["name"]: r for r in res}

    def corrected(res, names, g):
        return S35.family(lay, names, res, "corrected", g)

    pairs = neighbour_pairs(domain1)
    slices = {c: slice_index(labels1, named[c]) for c in anchors}
    report["slices"] = {c: {"index": y, "y_mm": y_mm(a.bank1, y)} for c, y in slices.items()}
    avg = {f"mask|{c}": coronal(labels1 == named[c], y) for c, y in slices.items()}
    avg.update({f"domain|{c}": coronal(domain1, y) for c, y in slices.items()})
    items = list(named.items())
    person = {}
    report.update(shares={}, sharpness={}, anchor_reads={}, fine_reads={}, fine_picks={}, fine_anchor_reads={},
                  coarse_anchor_reads={}, add_error={})
    for view, key in VIEWS.items():
        dom = SC3.masked_voxels(a.bank1, domain1, key)
        train = dom["train"]
        report["training_subjects"] = int(len(train))
        person[view] = dom["test"][0].copy()

        # A and E
        maps, sharp = domain_pass(train, cell1, pairs)
        for c, y in slices.items():
            for k, v in maps.items():
                avg[f"{view}|{c}|{k}"] = coronal(volume(v, domain1), y)
        report["sharpness"][view] = sharpness(sharp)
        note(f"{view}: averages and sharpness over {len(train)} training subjects")

        # C
        res_c = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(
            delayed(box_shares)(c, train[:, by_cell(np.flatnonzero(flat1 == v), cell1)], STAGE * 1000 + int(v))
            for c, v in items)
        worst = max(r["add_error"] for r in res_c)
        report["add_error"][view] = worst
        if worst > ADD_TOL:
            stop(f"G3: the split does not add up in a {view} box (relative error {worst:.1e})")
        report["shares"][view] = {r["name"]: {k: r[k] for k in r if k != "name"} for r in res_c}
        save()
        note(f"{view}: shares of 256 boxes (largest adding-up error {worst:.1e})")

        # D: G1 first (full 1 mm anchors, as stage 243), then the 1 mm-only part of every box and the anchors' 2 mm parts
        tasks = []
        for c in anchors:
            cols = np.flatnonzero(flat1 == named[c])
            tasks.append((f"{view}_1mm|{c}", train[:, cols], S43.box_rows(dom, picks, len(subjects), cols)))
            sc = by_cell(cols, cell1)
            tasks.append((f"{view}_2mmpart|{c}", split_parts(np.asarray(train[:, sc], np.float64))[0].astype(np.float32),
                          split_parts(S43.box_rows(dom, picks, len(subjects), sc).astype(np.float64))[0]
                          .astype(np.float32)))
        res = read_many(tasks)
        checks = [(f"{view} {c} {g}", corrected(res, [f"{view}_1mm|{c}"], g)[0], published[(view, c)][g])
                  for c in anchors for g in GROUPS]
        w = max(checks, key=lambda t: abs(t[1] - t[2]))
        report.setdefault("read_check", {})[view] = {"reads": len(checks), "max_diff": abs(w[1] - w[2]), "worst": w[0]}
        if abs(w[1] - w[2]) > READ_TOL:
            stop(f"G1: the full 1 mm anchor reads do not reproduce stage 243's ({w[0]}: {w[1]:.4f} against {w[2]:.4f})")
        report["anchor_reads"][view] = {c: {g: corrected(res, [f"{view}_1mm|{c}"], g)[0] for g in GROUPS}
                                        for c in anchors}
        report["coarse_anchor_reads"][view] = {
            c: {g: corrected(res, [f"{view}_2mmpart|{c}"], g)[0] for g in GROUPS} for c in anchors}
        save()
        note(f"G1 passes for {view}: {len(checks)} anchor reads of stage 243 (largest difference "
             f"{abs(w[1] - w[2]):.1e})")
        fine_res = {}
        for i in range(0, len(items), BATCH):
            tasks = []
            for c, v in items[i:i + BATCH]:
                sc = by_cell(np.flatnonzero(flat1 == v), cell1)
                tr = split_parts(np.asarray(train[:, sc], np.float64))[1].astype(np.float32)
                rows = split_parts(S43.box_rows(dom, picks, len(subjects), sc).astype(np.float64))[1].astype(np.float32)
                tasks.append((f"{view}_fine|{c}", tr, rows))
            fine_res.update(read_many(tasks))
        names = [f"{view}_fine|{c}" for c in named]
        fam = {g: corrected(fine_res, names, g) for g in GROUPS}
        report["fine_reads"][view] = {g: fam[g][0] for g in GROUPS}
        report["fine_picks"][view] = {g: sorted(set(p.split("|")[1] for p in fam[g][2])) for g in GROUPS}
        report["fine_anchor_reads"][view] = {c: {g: corrected(fine_res, [f"{view}_fine|{c}"], g)[0] for g in GROUPS}
                                             for c in anchors}
        save()
        note(f"{view}: the 1 mm-only part of {len(names)} boxes read alone")
        del dom, train

    report["anchor_reads_243_2mm"] = {view: {c: published2[(view, c)] for c in anchors} for view in VIEWS}
    report["calls"] = {view: {g: "carries" if report["fine_reads"][view][g] >= MARGIN else "no" for g in RULE_GROUPS}
                       for view in VIEWS}
    report["follows"] = follows(report["calls"])
    np.savez_compressed(out_dir / "avg245.npz", **{k: np.asarray(v, np.float32 if v.dtype != bool else bool)
                                                   for k, v in avg.items()})
    save()
    one = out_dir / "one_person"
    one.mkdir(exist_ok=True)
    key = person_png(one / "one_person.png", person, labels1, domain1, cell1, anchors, named)
    (one / "one_person.txt").write_text(
        "One person (the first test-split subject in bank order; no ID is written here). Columns: the whole coronal "
        "slice at 1 mm; the box at 1 mm; its 2 mm part; its 1 mm-only part. Orange: the box. The subject's left is on "
        "the left; superior is up.\n" + "\n".join(key) + "\n")
    note("one person's panel written under one_person/ (it stays on the cluster)")
    note("CALLS: " + "; ".join(f"{view} " + ", ".join(f"{g} {report['calls'][view][g]}" for g in RULE_GROUPS)
                               for view in VIEWS))


def follows(calls):
    hits = [f"{view} {g}" for view in calls for g in calls[view] if calls[view][g] == "carries"]
    if hits:
        return (f"the 1 mm-only detail carries size information ({', '.join(hits)}): a trained 1 mm readout is worth "
                "proposing; the user decides")
    return "this readout finds nothing in the 1 mm-only detail about these structures' sizes, which explains stage 243"


def quantiles(values):
    v = np.array([x for x in values if x is not None], float)
    return " / ".join(f"{q:.3f}" for q in np.quantile(v, (0.05, 0.5, 0.95))) if len(v) else "-"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    lines = ["== Stage 245, ADNI: what the 1 mm boxes hold that the 2 mm boxes do not (2 mm part and 1 mm-only part)"]
    if "cells" in rep:
        c = rep["cells"]
        lines.append(f"-- G2: offsets {rep['offsets']}; {c['two_mm']} 2 mm voxels, {c['one_mm']} 1 mm voxels, "
                     f"{c['boxes']} boxes")
    for view, r in rep.get("read_check", {}).items():
        lines.append(f"-- G1 {view}: {r['reads']} anchor reads of stage 243 reproduced (largest difference "
                     f"{r['max_diff']:.1e}, {r['worst']})")
    for view, e in rep.get("add_error", {}).items():
        lines.append(f"-- G3 {view}: the split adds up (largest relative error {e:.1e})")
    if "stopped" in rep:
        lines.append(f"STOPPED: {rep['stopped']}")
        text = "\n".join(lines)
        print(text)
        if summary:
            Path(summary).write_text(text + "\n")
        return 0
    lines.append(f"-- {rep['training_subjects']} training subjects (pictures, shares); {rep['subjects']} subjects "
                 "(reads)")
    for view, sh in rep["shares"].items():
        lines.append(f"-- shares, {view}, all boxes (5% / median / 95%): f {quantiles(x['f'] for x in sh.values())}; "
                     f"top 64 of the 1 mm box keep: 2 mm part {quantiles(x['kept_coarse'] for x in sh.values())}, "
                     f"1 mm-only part {quantiles(x['kept_fine'] for x in sh.values())}; 2 mm part's own top 64 "
                     f"{quantiles(x['own_coarse'] for x in sh.values())}; 1 mm-only part's own top 64 "
                     f"{quantiles(x['own_fine'] for x in sh.values())} (white noise "
                     f"{quantiles(x['noise_own_fine'] for x in sh.values())})")
        for c in rep["anchor_reads"][view]:
            x = sh[c]
            lines.append(f"   {c}: f {x['f']:.3f}; kept 2 mm part {x['kept_coarse']:.3f}, 1 mm-only part "
                         f"{x['kept_fine']:.3f}; own top 64: 2 mm part {x['own_coarse']:.3f}, 1 mm-only part "
                         f"{x['own_fine']:.3f} (white noise {x['noise_own_fine']:.3f})")
    for view in rep["fine_reads"]:
        lines.append(f"-- reads, {view} (corrected):" + "".join(f"{g:>9s}" for g in GROUPS))
        lines.append(f"   1 mm-only part, best box   " + "".join(f"   {rep['fine_reads'][view][g]:+.3f}"
                                                             for g in GROUPS)
                     + "   (boxes: " + "; ".join(f"{g} {','.join(rep['fine_picks'][view][g])}" for g in GROUPS) + ")")
        for c in rep["anchor_reads"][view]:
            for label, src in (("1 mm (stage 243)", rep["anchor_reads"]), ("2 mm (stage 243)", rep["anchor_reads_243_2mm"]),
                               ("2 mm part", rep["coarse_anchor_reads"]), ("1 mm-only part", rep["fine_anchor_reads"])):
                lines.append(f"   {c} {label:17s}" + "".join(f"   {src[view][c][g]:+.3f}" for g in GROUPS))
    for view, s in rep["sharpness"].items():
        q = s["share_quantiles"]
        lines.append(f"-- sharpness by direction, {view} (share of neighbour differences, median [5%, 95%]): " + "; ".join(
            f"{ax} {q[ax]['0.5']:.3f} [{q[ax]['0.05']:.3f}, {q[ax]['0.95']:.3f}]" for ax in AXES))
    lines.append("CALLS (R245, the 1 mm-only part's best-box read >= .035): " + "; ".join(
        f"{view} " + ", ".join(f"{g} {rep['calls'][view][g]}" for g in RULE_GROUPS) for view in rep["calls"])
                 + f"; what follows: {rep['follows']}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("path")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        return rules(a.path, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    for k in ("bank", "bank1", "work", "parcels", "rep243"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--anchor-boxes", help="comma-separated box names (default: 214, 028 and 121)")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    score(a.out_dir, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
