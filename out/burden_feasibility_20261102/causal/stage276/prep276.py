"""Stage 276's preparation (rules in causal/stage276/NOTES.md, written 20 Dec before any of its results), on the cluster,
CPU only. Per-person arrays and lists stay on the cluster; prep.json holds aggregates only.

  python prep276.py dups OUT --extra DIR --bank DIR          # near-duplicates: kept list OUT/extra_keep.npy, gate N
  python prep276.py bank192 OUT --stage246 DIR --reference DIR --workers W   # the 1 mm extra bank OUT/extra192
  python prep276.py gate-o OUT --extra DIR                   # gate O: the 1 mm extra bank against the 2 mm one
  python prep276.py digests OUT --extra DIR                  # gate E: the digests the trainer will print

Each step adds its part to OUT/prep.json.

- dups: over the voxels non-zero in at least half of the bank's training T1s, each 2 mm T1 row (the extra bank's and the
  bank's 1,552: train, val, test) is standardized; a pair with T1 r >= .80 is a near-duplicate. Extra rows linked by
  such pairs form groups; the first row of each group is kept; an extra row with any bank person at r >= .80 is dropped.
- bank192: stage 246's extra246.build (QC and adni_bank's steps) on the same chain outputs, with the 1 mm bank
  (bank_n4_192: blocks of 1, a 192^3 box) as the reference, into OUT/extra192. Scans only (no residual).
- gate-o: train_ids equal; for 200 rows drawn with seed 276, each 1 mm row's 2 x 2 x 2 block mean (the blocks the 2 mm
  bank averaged, located from adni_bank's trim and box rules) correlates with every drawn 2 mm row over the voxels where
  all eight 1 mm voxels and the 2 mm voxel are non-zero; passes if each row's best is its own and the median own r >= .95.
- digests: warm.extra_digest of each extra bank (the two scan arrays) and the kept list's sha256.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

THRESHOLD = 0.80
DRAWN, SEED = 200, 276
GATE_O_R = 0.95
SPLITS = ("train", "val", "test")
COHORT = {"ADNI_MRI": "ADNI", "ADNI2_Baseline": "ADNI", "SABRE": "SABRE", "EPAD": "EPAD", "PREVENTAD": "PREVENT-AD",
          "PREVENT-AD": "PREVENT-AD", "POPPY": "POPPY"}


def update(out, key, value):
    path = Path(out) / "prep.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report[key] = value
    path.write_text(json.dumps(report, indent=1))


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- near-duplicates -------------------------------------------------------------------------------------------------


def common_mask(rows, chunk=64):
    """Voxels non-zero in at least half of ``rows``."""
    count = np.zeros(rows.shape[1:], dtype=np.int32)
    for s in range(0, len(rows), chunk):
        count += (np.asarray(rows[s: s + chunk]) != 0).sum(0)
    return count >= 0.5 * len(rows)


def standardized(rows, mask, chunk=64):
    """(n, voxels) float32, each row over ``mask`` with mean 0 and unit norm, so a dot product is a correlation."""
    out = np.empty((len(rows), int(mask.sum())), dtype=np.float32)
    for s in range(0, len(rows), chunk):
        x = np.asarray(rows[s: s + chunk], dtype=np.float32)[:, mask]
        x -= x.mean(1, keepdims=True)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        out[s: s + len(x)] = x
    return out


def groups_of(n, pairs):
    """Union-find over ``pairs`` of row numbers 0..n-1; returns each row's group root (the group's smallest row)."""
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        a, b = root(int(i)), root(int(j))
        if a != b:
            parent[max(a, b)] = min(a, b)
    return np.asarray([root(i) for i in range(n)])


def kept_list(n, extra_pairs, bank_hits):
    """The first row of each group, less any row with a bank near-duplicate (both as the rules say)."""
    roots = groups_of(n, extra_pairs)
    firsts = np.flatnonzero(roots == np.arange(n))
    hit = set(int(j) for j in bank_hits)
    return np.asarray([i for i in firsts if int(i) not in hit], dtype=np.int64), roots


def near_pairs(e, b, threshold=THRESHOLD):
    """Extra-extra pairs (i < j) and extra-bank pairs (i, k) at r >= threshold, with their r; and each extra row's
    largest r with any other extra row."""
    ee = e @ e.T
    np.fill_diagonal(ee, -np.inf)
    nearest = ee.max(1)
    i, j = np.nonzero(np.triu(ee >= threshold, 1))
    eb = e @ b.T
    k, m = np.nonzero(eb >= threshold)
    return (np.stack([i, j], 1), ee[i, j]), (np.stack([k, m], 1), eb[k, m]), nearest


def summary(values):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return None
    return {"n": int(len(v)), "median": round(float(np.median(v)), 4), "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4)}


def dups(out, extra, bank):
    out, extra, bank = Path(out), Path(extra), Path(bank)
    t1 = np.load(extra / "train_t1.npy", mmap_mode="r")
    bank_t1 = {s: np.load(bank / f"{s}_t1.npy", mmap_mode="r") for s in SPLITS}
    mask = common_mask(bank_t1["train"])
    e = standardized(t1, mask)
    b = np.concatenate([standardized(bank_t1[s], mask) for s in SPLITS])
    (ep, er), (bp, br), nearest = near_pairs(e, b)
    n = len(e)
    keep, roots = kept_list(n, ep, bp[:, 0])
    # Gate N on the kept rows.
    ek = e[keep]
    within = ek @ ek.T
    np.fill_diagonal(within, -np.inf)
    gate_n = bool(within.max() < THRESHOLD and (ek @ b.T).max() < THRESHOLD)
    # Described: FLAIR r and byte copies of the pairs, cohorts.
    flair = np.load(extra / "train_flair.npy", mmap_mode="r")
    involved = sorted(set(ep.ravel().tolist()))
    fl = dict(zip(involved, standardized(flair[involved], mask))) if involved else {}
    flair_r = [float(fl[i] @ fl[j]) for i, j in ep]
    byte_copies = int(sum(np.array_equal(np.asarray(t1[i]), np.asarray(t1[j])) for i, j in ep))
    rows = {}
    with open(extra / "manifest.csv") as stream:
        import csv

        for r in csv.DictReader(stream):
            if int(r["row"]) >= 0:
                rows[int(r["row"])] = COHORT.get(r["folder"], r["folder"])
    cohort = [rows[i] for i in range(n)]
    in_pairs = set(involved) | set(bp[:, 0].tolist())
    others = [float(nearest[i]) for i in range(n) if i not in in_pairs]
    path = out / "extra_keep.npy"
    np.save(path, keep)
    report = {
        "voxels": int(mask.sum()), "extra_rows": n, "bank_rows": int(len(b)), "threshold": THRESHOLD,
        "extra_pairs": int(len(ep)), "extra_pairs_by_cohort": dict(Counter(f"{cohort[i]}-{cohort[j]}" for i, j in ep)),
        "extra_pair_t1_r": summary(er), "extra_pair_flair_r": summary(flair_r), "byte_copy_pairs": byte_copies,
        "groups_with_more_than_one": int(sum(np.bincount(roots, minlength=n) > 1)),
        "bank_pairs": int(len(bp)), "bank_pair_t1_r": summary(br),
        "nearest_r_other_rows": {"median": round(float(np.median(others)), 4),
                                 "p95": round(float(np.percentile(others, 95)), 4),
                                 "max": round(float(np.max(others)), 4)},
        "kept": int(len(keep)), "dropped": int(n - len(keep)),
        "kept_by_cohort": dict(Counter(cohort[i] for i in keep)),
        "dropped_by_cohort": dict(Counter(cohort[i] for i in range(n) if i not in set(keep.tolist()))),
        "keep_sha256": sha256(path), "gate_n": gate_n,
        "equal_passes_step": int(round((1121 + len(keep)) / 1121 * 10)) * 2000,
    }
    update(out, "dups", report)
    print(json.dumps(report, indent=1), flush=True)
    print(f"gate N {'passes' if gate_n else 'FAILS'}; kept {len(keep)} of {n}", flush=True)


# --- the 1 mm extra bank ---------------------------------------------------------------------------------------------


def bank192(out, stage246, reference, workers):
    import extra246

    target = (Path(out) / "extra192").resolve()
    if target.exists():
        raise SystemExit(f"{target} exists")
    meta = extra246.build(str(stage246), "extra", str(target), str(reference), workers)
    update(out, "bank192", {"kept": meta["kept"], "selected": meta["selected"], "unfinished": meta["unfinished"],
                            "per_folder": meta["per_folder"], "largest_cut_ml": meta["largest_cut_ml"],
                            "settings": meta["settings"]})


def box_offset(n, k, res):
    """Grid index of box voxel 0 after adni_bank's block_mean trim (blocks of k) and centre_box (edge res), in units of
    the input grid: box voxel j covers input voxels k * j + offset ... k * j + offset + k - 1."""
    trim = (n % k) // 2
    m = n // k
    shift = (m - res) // 2 if m >= res else -((res - m) // 2)
    return k * shift + trim


def block_pairs(shape1mm, res2=96, res1=192):
    """Per axis, (first 2 mm box voxel, last + 1, the 1 mm box index of its first block voxel): the 2 mm box voxels
    whose two 1 mm voxels both lie inside the 1 mm box."""
    out = []
    for n in shape1mm:
        c = box_offset(n, 2, res2) - box_offset(n, 1, res1)  # 1 mm box index of 2 mm box voxel 0's first voxel
        lo = max(0, -(c // 2) if c < 0 else 0)
        while 2 * lo + c < 0:
            lo += 1
        hi = res2
        while 2 * (hi - 1) + c + 1 >= res1:
            hi -= 1
        out.append((lo, hi, 2 * lo + c))
    return out


def block_view(x1, x2, pairs):
    """(2 mm values, 1 mm block means, both-valid mask) on the voxels block_pairs gives."""
    (a0, a1, i0), (b0, b1, j0), (c0, c1, k0) = pairs
    sub2 = x2[a0:a1, b0:b1, c0:c1].astype(np.float32)
    sub1 = x1[i0: i0 + 2 * (a1 - a0), j0: j0 + 2 * (b1 - b0), k0: k0 + 2 * (c1 - c0)].astype(np.float32)
    s = sub1.reshape(a1 - a0, 2, b1 - b0, 2, c1 - c0, 2)
    valid = (s != 0).all((1, 3, 5)) & (sub2 != 0)
    return sub2, s.mean((1, 3, 5)), valid


def gate_o(out, extra, shape1mm=(181, 217, 181)):
    out, extra = Path(out), Path(extra)
    x1dir = out / "extra192"
    ids_equal = bool(np.array_equal(np.load(x1dir / "train_ids.npy"), np.load(extra / "train_ids.npy")))
    one = np.load(x1dir / "train_t1.npy", mmap_mode="r")
    two = np.load(extra / "train_t1.npy", mmap_mode="r")
    pairs = block_pairs(shape1mm)
    drawn = np.sort(np.random.default_rng(SEED).choice(len(two), min(DRAWN, len(two)), replace=False))
    views = [block_view(np.asarray(one[i]), np.asarray(two[i]), pairs) for i in drawn]
    r = np.empty((len(drawn), len(drawn)))
    for a, (_, m1, v1) in enumerate(views):
        for b, (x2, _, v2) in enumerate(views):
            valid = v1 & v2
            r[a, b] = np.corrcoef(m1[valid], x2[valid])[0, 1]
    own = np.diag(r)
    best_is_own = bool((r.argmax(1) == np.arange(len(drawn))).all())
    passed = ids_equal and len(one) == len(two) and best_is_own and float(np.median(own)) >= GATE_O_R
    report = {"ids_equal": ids_equal, "rows": [int(len(one)), int(len(two))], "drawn": int(len(drawn)),
              "best_is_own": best_is_own, "own_r": summary(own),
              "other_r_max": round(float(r[~np.eye(len(drawn), dtype=bool)].max()), 4),
              "blocks": [list(map(int, p)) for p in pairs], "gate_o": passed}
    update(out, "gate_o", report)
    print(json.dumps(report, indent=1), flush=True)
    print(f"gate O {'passes' if passed else 'FAILS'}", flush=True)


def digests(out, extra):
    import warm

    out = Path(out)
    report = {}
    for name, root in (("X2", Path(extra)), ("X1", out / "extra192")):
        rows, digest = warm.extra_digest(root, "t1", False)
        report[name] = {"rows": rows, "sha256": digest}
    report["keep_sha256"] = sha256(out / "extra_keep.npy")
    report["warm"] = warm.__file__
    update(out, "digests", report)
    print(json.dumps(report, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="step", required=True)
    d = sub.add_parser("dups")
    d.add_argument("out")
    d.add_argument("--extra", required=True)
    d.add_argument("--bank", required=True)
    b = sub.add_parser("bank192")
    b.add_argument("out")
    b.add_argument("--stage246", required=True)
    b.add_argument("--reference", required=True)
    b.add_argument("--workers", type=int, default=8)
    g = sub.add_parser("gate-o")
    g.add_argument("out")
    g.add_argument("--extra", required=True)
    h = sub.add_parser("digests")
    h.add_argument("out")
    h.add_argument("--extra", required=True)
    a = p.parse_args()
    if a.step == "dups":
        dups(a.out, a.extra, a.bank)
    elif a.step == "bank192":
        bank192(a.out, a.stage246, a.reference, a.workers)
    elif a.step == "gate-o":
        gate_o(a.out, a.extra)
    else:
        digests(a.out, a.extra)


if __name__ == "__main__":
    main()
