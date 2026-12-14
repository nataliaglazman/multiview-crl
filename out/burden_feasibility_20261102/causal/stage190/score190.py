"""Stage 190's check, on the cluster (rules in causal/stage190/NOTES.md): rule R190, do the 16 GEO16 regions' 1 mm
voxels read more of their regions' anatomy than their 2 mm voxels? Only aggregates leave the cluster (score.json,
checked for subject IDs by the job). Labels only score.

Reused unchanged: stage 156's region_adni (crop_voxels, pcs, step_a, read_crop, unique_parts, bank_index,
column_groups, load_work, set_crops) and stage 179's score179 (subjects_156, compare_step, acq_read, lower).
  - 2 mm: stage 156's GEO16 step A, recomputed from the cached inputs; the job stops unless it is within .02 of
    GEO16.json.
  - 1 mm: stage 156's GEO16 map with each 2 mm voxel split into its eight 1 mm voxels on the 1 mm bank's grid
    (amendment A1: adni_bank.py centres the two boxes 1 mm apart on the 181-voxel axes; the offsets come from the
    banks' bank_meta.json); the 1 mm bank's voxels per region and view; the training subjects' top 64 components; the
    same step A.
Checks before any 1 mm read: stage 156's subjects rebuilt exactly; both banks hold the same subjects in the same order;
alignment (8 training subjects per view: on that grid, the 1 mm scan's brain-voxel 2x2x2 block means, as adni_bank.py's
block_mean builds the 2 mm bank, correlate with the 2 mm scan at r >= .99 over the 2 mm brain voxels, and better than
the blocks moved by one 1 mm voxel along any axis; the old grid's r is described); each 1 mm region holds 8 times its
2 mm voxels, and none wraps around the box.

R190: entries are the (region, group) pairs read at >= .10 at either size (unique parts, lower view); gain = 1 mm -
2 mm. (a) the pairs in MTL, THICK, DGM, WMH and ASYM reaching .10 at 1 mm; (b) the median gain over the entries and the
share gaining. 1 mm helps: (a) >= 2, or (b) median >= .05 with >= 2/3 gaining; does not help: (a) none and (b) short;
otherwise unresolved.

    python score190.py OUT_JSON --work W --bank2 BANK_96 --bank1 BANK_192 [stage 156's inputs, as stage 179's job
                       passes them] [--jobs 16]
    python score190.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENTRY, BETTER, SHARE, NEW_PAIRS = 0.10, 0.05, 2 / 3, 2
BLANK = ("MTL", "THICK", "DGM", "WMH", "ASYM")
ALIGN_R, ALIGN_N = 0.99, 8
REGIONS = 16
VIEW_KEYS = {"T1": "t1", "FLAIR": "flair"}


def upsample(labels):
    """Each 2 mm voxel split into its eight 1 mm voxels."""
    return np.asarray(labels).repeat(2, 0).repeat(2, 1).repeat(2, 2)


def block_means(x):
    n0, n1, n2 = (s // 2 for s in x.shape)
    return x[:2 * n0, :2 * n1, :2 * n2].reshape(n0, 2, n1, 2, n2, 2).mean((1, 3, 5))


def bank_start(n, k, res):
    """adni_bank.py's geometry on one axis of n input voxels: the input index of bank voxel 0's first input voxel.
    block_mean trims (n % k) // 2 voxels at the start; centre_box then crops (n // k - res) // 2 blocks at the start,
    or pads (res - n // k) // 2."""
    nb = n // k
    s = (nb - res) // 2 if nb >= res else -((res - nb) // 2)
    return (n % k) // 2 + k * s


def grid_offsets(bank1, bank2):
    """Per axis, the 1 mm bank index of each 2 mm voxel's first 1 mm voxel minus twice the 2 mm index (amendment A1),
    from the banks' bank_meta.json: one input grid, 1 mm and 2 mm blocks, boxes of one size."""
    m1, m2 = (json.loads((Path(b) / "bank_meta.json").read_text()) for b in (bank1, bank2))
    g1, g2 = m1["input_grid"], m2["input_grid"]
    if g1["shape"] != g2["shape"] or g1["affine"] != g2["affine"]:
        raise SystemExit("the 1 mm and 2 mm banks were cut from different input grids")
    if (m1["block"], m2["block"]) != (1, 2) or m1["res"] != 2 * m2["res"]:
        raise SystemExit(f"the banks are not 1 mm and 2 mm boxes of one size: blocks {m1['block']}/{m2['block']}, "
                         f"res {m1['res']}/{m2['res']}")
    return tuple(int(bank_start(n, 2, m2["res"]) - bank_start(n, 1, m1["res"])) for n in g1["shape"])


def to_1mm(labels, offsets):
    """Each 2 mm voxel split into its eight 1 mm voxels on the 1 mm bank's grid; stops if a region would wrap."""
    up = upsample(labels)
    for ax, o in enumerate(offsets):
        if o:
            n = up.shape[ax]
            edge = up.take(range(0, -o) if o < 0 else range(n - o, n), axis=ax)
            if np.isin(edge, range(REGIONS)).any():
                raise SystemExit("a region would wrap around the 1 mm box")
            up = np.roll(up, o, axis=ax)
    return up


def masked_block_means(x):
    """Each 2x2x2 block's mean over its brain (non-zero) voxels, 0 where under half the block is brain: adni_bank.py's
    block_mean, which built the 2 mm bank."""
    import adni_bank as B

    return B.block_mean(x, x != 0, 2)[0]


def same_subjects(bank1, bank2):
    for split in ("train", "val", "test"):
        a = np.load(Path(bank1) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        b = np.load(Path(bank2) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        if a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


def alignment(bank1, bank2, offsets, n=ALIGN_N):
    """Per view and training subject: r between the 2 mm scan and the 1 mm scan's brain-voxel block means on the 1 mm
    bank's grid (offsets), over the 2 mm brain voxels; the best r with those blocks moved by one 1 mm voxel along any
    axis; and, described, r on the old grid (no offsets)."""
    out = {}
    back = tuple(-o for o in offsets)
    for view, key in VIEW_KEYS.items():
        a1 = np.load(Path(bank1) / f"train_{key}.npy", mmap_mode="r")
        a2 = np.load(Path(bank2) / f"train_{key}.npy", mmap_mode="r")
        r0, best, old = [], [], []
        for i in range(min(n, len(a2))):
            x1, x2 = np.asarray(a1[i], np.float64), np.asarray(a2[i], np.float64)
            m = x2 != 0

            def r(y):
                return float(np.corrcoef(masked_block_means(y)[m], x2[m])[0, 1])

            y = np.roll(x1, back, axis=(0, 1, 2))
            r0.append(r(y))
            best.append(max(r(np.roll(y, d, axis=ax)) for ax in range(3) for d in (-1, 1)))
            old.append(r(x1))
        out[view] = {"r": r0, "best_shifted": best, "old_grid": old}
    return out


def aligned(al):
    return all(min(v["r"]) >= ALIGN_R and all(r > s for r, s in zip(v["r"], v["best_shifted"])) for v in al.values())


def features_1mm(R, bank1, parcels2, subjects, where, offsets):
    up = to_1mm(parcels2, offsets)
    masks = {f"GEO16_{i:02d}": up == i for i in range(REGIONS)}
    vox, _ = R.crop_voxels(bank1, masks)
    feats = {}
    for c in masks:
        for v in R.VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in ("train", "val", "test")}
            rows = np.stack([per[where[s][0]][where[s][1]] for s in subjects])
            feats[f"{c}_{v}"] = R.pcs(per["train"], rows)
        for sp in ("train", "val", "test"):
            for v in R.VIEWS:
                vox[(sp, v)][c] = None
    return feats, {c: int(m.sum()) for c, m in masks.items()}


def summarize(rep):
    import score179 as S

    entries, new = [], []
    for k in range(REGIONS):
        c = f"GEO16_{k:02d}"
        for g in rep["groups"]:
            one = S.lower(rep["one_mm"][c], "unique", g)
            two = S.lower(rep["two_mm"][c], "unique", g)
            if one >= ENTRY or two >= ENTRY:
                entries.append({"region": c, "group": g, "one_mm": one, "two_mm": two, "gain": one - two})
            if g in BLANK and one >= ENTRY:
                new.append({"region": c, "group": g, "one_mm": one, "two_mm": two})
    gains = [e["gain"] for e in entries]
    med = float(np.median(gains)) if gains else None
    gaining = sum(x > 0 for x in gains)
    more = bool(gains) and med >= BETTER and gaining / len(gains) >= SHARE
    if len(new) >= NEW_PAIRS or more:
        verdict = "1 mm helps: the regions' 1 mm voxels read more of their anatomy"
    elif not new:
        verdict = "1 mm does not help"
    else:
        verdict = "unresolved"
    return {"entries": entries, "new": new, "median_gain": med, "gaining": gaining, "more": more, "verdict": verdict}


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S

    work = Path(a.work)
    z, _, feats2, _ = R.load_work(work)
    facts = json.loads((work / "facts.json").read_text())
    cached = json.loads((work / "GEO16.json").read_text())["step_a"]
    parcels2 = np.load(work / "parcels.npz")["GEO16"]
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        raise SystemExit(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    acq = np.load(work / "inputs.npz")["acq"]
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    if not same_subjects(a.bank1, a.bank):
        raise SystemExit("the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = grid_offsets(a.bank1, a.bank)
    print(f"grid: each 2 mm voxel i covers 1 mm voxels 2i{offsets[0]:+d}.. on axis 0, 2i{offsets[1]:+d}.. on axis 1, "
          f"2i{offsets[2]:+d}.. on axis 2", flush=True)
    al = alignment(a.bank1, a.bank, offsets)
    print("alignment: " + "; ".join(f"{v} r {min(x['r']):.4f}-{max(x['r']):.4f}, best shifted "
                                    f"{max(x['best_shifted']):.4f}, old grid {max(x['old_grid']):.4f}"
                                    for v, x in al.items()), flush=True)
    if not aligned(al):
        raise SystemExit(f"alignment fails (r >= {ALIGN_R} and better than any one-voxel shift)")
    unique = R.unique_parts(z, groups, a.jobs)
    crops = R.set_crops("GEO16", feats2)
    voxels2 = facts["crops"]["GEO16"]
    step2, _ = R.step_a(feats2, crops, z, groups, voxels2, a.jobs, unique)
    misses = S.compare_step(step2, cached)
    if misses:
        raise SystemExit(f"stage 156's GEO16 step A does not recompute within .02: {misses[:5]}")
    print("2 mm: stage 156's GEO16 step A recomputed within .02", flush=True)
    where = R.bank_index(a.bank1)
    feats1, voxels1 = features_1mm(R, a.bank1, parcels2, subjects, where, offsets)
    if any(voxels1[c] != 8 * voxels2[c] for c in crops):
        raise SystemExit("a 1 mm region does not hold 8 times its 2 mm voxels")
    print(f"1 mm: 16 regions' components built ({min(voxels1.values())}-{max(voxels1.values())} voxels)", flush=True)
    step1, _ = R.step_a(feats1, crops, z, groups, voxels1, a.jobs, unique)
    print("1 mm: step A read", flush=True)
    rep = {"stage": "190", "part": "adni", "groups": list(groups), "subjects": int(len(subjects)),
           "offsets": list(offsets), "alignment": al,
           "voxels": {"two_mm": voxels2, "one_mm": voxels1}, "two_mm": step2["regions"], "one_mm": step1["regions"]}
    keys = [(size, c, v) for size in ("two_mm", "one_mm") for c in crops for v in VIEW_KEYS]
    src = {"two_mm": feats2, "one_mm": feats1}
    acq_rows = Parallel(n_jobs=a.jobs, backend="loky")(delayed(S.acq_read)(src[s][f"{c}_{v}"], acq) for s, c, v in keys)
    rep["acquisition"] = {}
    for (s, c, v), r in zip(keys, acq_rows):
        rep["acquisition"].setdefault(s, {}).setdefault(c, {})[v] = r
    rep["r190"] = summarize(rep)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"R190: {rep['r190']['verdict']}", flush=True)
    return rep


def rules(path, summary=None):
    import score179 as S

    rep = json.loads(Path(path).read_text())
    sm = summarize(rep)
    groups = rep["groups"]
    al = rep["alignment"]
    lines = [f"stage 190, ADNI: {rep['subjects']} subjects (stage 156's), the 16 GEO16 regions' 64 voxel components at "
             f"1 mm against 2 mm; groups {', '.join(groups)}"]
    lines.append("-- checks: subjects rebuilt; banks hold the same subjects; 2 mm step A within .02 of stage 156; "
                 f"1 mm grid offsets {tuple(rep['offsets'])} (amendment A1); alignment "
                 + "; ".join(f"{v} r {min(x['r']):.4f} (best one-voxel shift {max(x['best_shifted']):.4f}; old grid "
                             f"{max(x['old_grid']):.4f})" for v, x in al.items()))
    lines.append("-- entries (unique parts, lower view; read >= .10 at either size): region group | 1 mm | 2 mm | gain")
    for e in sm["entries"]:
        lines.append(f"  {e['region']} {e['group']:6s} | {e['one_mm']:.2f} | {e['two_mm']:.2f} | {e['gain']:+.2f}")
    lines.append(f"rule R190 (a): pairs in {', '.join(BLANK)} reaching .10 at 1 mm: {len(sm['new'])}"
                 + (" (" + ", ".join(f"{x['region']} {x['group']} {x['one_mm']:.2f}" for x in sm["new"]) + ")"
                    if sm["new"] else ""))
    lines.append(f"rule R190 (b): {len(sm['entries'])} entries; median gain "
                 + (f"{sm['median_gain']:+.3f}; {sm['gaining']} of {len(sm['entries'])} gaining" if sm["entries"]
                    else "none"))
    lines.append(f"rule R190: {sm['verdict']}")
    lines.append("-- described")
    for kind in ("unique", "raw"):
        txt = []
        for g in groups:
            one = max(S.lower(rep["one_mm"][f"GEO16_{k:02d}"], kind, g) for k in range(REGIONS))
            two = max(S.lower(rep["two_mm"][f"GEO16_{k:02d}"], kind, g) for k in range(REGIONS))
            txt.append(f"{g} {one:.2f}/{two:.2f}")
        lines.append(f"  best region, {kind}, 1 mm/2 mm: " + "; ".join(txt))
    raw = [S.lower(rep["one_mm"][c], "raw", g) - S.lower(rep["two_mm"][c], "raw", g)
           for c in rep["two_mm"] for g in groups
           if max(S.lower(rep["one_mm"][c], "raw", g), S.lower(rep["two_mm"][c], "raw", g)) >= ENTRY]
    if raw:
        lines.append(f"  raw reads (pairs >= .10 at either size): {len(raw)}; median gain {np.median(raw):+.3f}; "
                     f"{sum(x > 0 for x in raw)} gaining")
    for size in ("one_mm", "two_mm"):
        acq = [min(v.values()) for v in rep["acquisition"][size].values()]
        lines.append(f"  acquisition read from the {size.replace('_', ' ')} components (lower view): median "
                     f"{np.median(acq):.2f}, max {max(acq):.2f}")
    v1, v2 = rep["voxels"]["one_mm"], rep["voxels"]["two_mm"]
    lines.append(f"  voxels per region: 2 mm {min(v2.values())}-{max(v2.values())}; 1 mm {min(v1.values())}-"
                 f"{max(v1.values())}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out", type=Path)
        p.add_argument("--summary", type=Path)
        a = p.parse_args(argv)
        return rules(a.out, a.summary)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--work", required=True)
    p.add_argument("--bank2", dest="bank", required=True)
    p.add_argument("--bank1", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    sys.exit(main())
