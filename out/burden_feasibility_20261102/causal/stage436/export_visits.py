"""Two-visit check (rules: RULES.md beside this file). The saved 2 mm networks on ADNI's paper people (one visit) and on the new people (two visits). Processor only, nothing is trained.

  python export_visits.py people O --adni A        # who is read, their FreeSurfer values, near-twins; O/local (rows of people: stay on the cluster)
  python export_visits.py codes O --adni A --jobs J    # O/feat/{kind}{seed}.npz; check 1
Layer and boxes are stage 432's (export432.py, imported): code (512) and the 8 mm layer averaged in 256 boxes (8,192), for each scan.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

SEEDS, VIEWS, SPLITS = (42, 1, 2), ("t1", "flair"), ("train", "val", "test")
HEAD = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}"
NETS = {  # kind: (run, step, the stage whose saved code it must give again)
    "s": (HEAD.format("", "aeenc", "{}"), 20000, "stage333"), "t": ("adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}", 40000, "stage353"),
    "q": (HEAD.format("", "aerecon", "{}"), 20000, "stage344"), "m": (HEAD.format("small256w4_", "aeenc", "{}"), 20000, "stage415"),
    "b": (HEAD.format("own256share_", "aerecon", "{}"), 20000, "stage420"), "u": (None, 0, None)}
FOUR = ("brain", "ventricle", "hippocampus", "wmh")
VISITS = {"far": "stage319/visits", "near": "stage327/near"}
TOL, START, BATCH, TWIN = 1e-2, 1e-3, 16, .80


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def bank_ids(A):
    return [np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]


def small(x):
    """Scans at 4 mm, centred, length 1."""
    n = x.shape[-1] // 2
    z = np.asarray(x, np.float32).reshape(len(x), n, 2, n, 2, n, 2).mean((2, 4, 6)).reshape(len(x), -1)
    z -= z.mean(1, keepdims=True)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def people(O, A):
    import adni_anchors as AA
    import shared_measures as SM

    ids = bank_ids(A)
    everyone, trained = np.concatenate(ids), set(ids[0])
    if not np.array_equal(np.load(A / "stage384/ids.npy").astype(str), everyone):
        raise SystemExit("PEOPLE FAIL: other people than stage 384's, or another order")
    with np.load(A / "stage384/local/people.npz") as d:
        bank, held = d["rows"], d["held"]
    if (int((~held).sum()), int(held.sum())) != (710, 272) or not set(everyone[bank[~held]]) <= trained or set(everyone[bank[held]]) & trained:
        raise SystemExit("PEOPLE FAIL: not the paper's 710 and 272")
    by_image, _, columns = AA.freesurfer_rows(A / "stage138/freesurfer.csv")
    cols = SM.measure_columns(columns)

    def values(uid, subject):
        """the four measures, then every other FreeSurfer measure (log(1 + x), thickness as it is), nan where missing; None without a row"""
        row = by_image.get(int(float(uid))) if uid else None
        if row is None:
            return None
        if row["PTID"] != subject:
            raise SystemExit("PEOPLE FAIL: a FreeSurfer row is another person's")
        four, bad = AA.anchors_of(row, []), SM.failed(row, ("OVERALLQC",))
        fine = {f: not bad and not SM.failed(row, SM.LOBE_QC if f in SM.CORTICAL else SM.SUBCORTICAL_QC) for f in SM.FAMILIES}
        rest = [SM.positive(row.get(c)) if fine[f] else np.nan for c, f in cols]
        return np.r_[[four[m] for m in FOUR], [x if f == "TA" else np.log1p(x) for x, (_, f) in zip(rest, cols)], np.log(SM.positive(row.get(SM.ICV))) if not bad else np.nan]

    uid = {r["subject"]: r["fs_imageuid"] for r in rows_of(A / "stage105/anchors.csv")}
    y_bank = np.stack([values(uid[s], s) for s in everyone[bank]])
    new, y1, y2, counts = [], [], [], {}
    for where, folder in VISITS.items():
        keep, table = np.load(A / folder / "keep.npy"), rows_of(A / folder / "people.csv")
        if len(keep) != len(table):
            raise SystemExit("PEOPLE FAIL: keep.npy and people.csv differ")
        for i, r in enumerate(table):
            if r["subject"] in trained:
                continue
            counts["never trained on"] = counts.get("never trained on", 0) + 1
            if not keep[i]:
                continue
            counts["and both visits line up"] = counts.get("and both visits line up", 0) + 1
            a, b = values(r["fs_uid1"], r["subject"]), values(r["fs_uid2"], r["subject"])
            if a is None or b is None:
                continue
            split = next((s for s, x in zip(SPLITS, ids) if r["subject"] in x), "outside")
            new.append((where, i, float(r["gap_years"]), bool(r["scanner1"]) and bool(r["scanner2"]), r["scanner1"] == r["scanner2"], split, r["subject"]))
            y1.append(a), y2.append(b)
    y1, y2, gap = np.stack(y1), np.stack(y2), np.array([x[2] for x in new])
    fit = ~held
    # last four columns: the four measures with head size taken out as the paper does it, by a line on log head size learned on the 710, at each visit with that visit's own head size
    line = lambda y: np.column_stack([np.ones(len(y)), y[:, -1]])
    b = np.linalg.lstsq(line(y_bank)[fit], y_bank[fit, :4], rcond=None)[0]
    y_bank, y1, y2 = (np.hstack([y[:, :-1], y[:, :4] - line(y) @ b]) for y in (y_bank, y1, y2))
    use = np.isfinite(y_bank).all(0)  # measures that all 982 have; the four must be among them
    if not use[:4].all() or not use[-4:].all() or len({x[6] for x in new}) != len(new) or (gap == 0).any():
        raise SystemExit("PEOPLE FAIL: a main measure is missing in the 982, a person is there twice, or two visits have one date")
    # near-twins: another ID whose T1 at 4 mm is as alike as one person's two scans (stages 262 and 276 used .80)
    train = np.concatenate([small(np.load(A / "bank_n4_96/train_t1.npy", mmap_mode="r")[i : i + 64]) for i in range(0, len(ids[0]), 64)])
    twin = np.zeros(len(new))
    for where, folder in VISITS.items():
        at = [k for k, x in enumerate(new) if x[0] == where]
        if at:
            twin[at] = (small(np.load(A / folder / "visit1_t1.npy", mmap_mode="r")[[new[k][1] for k in at]]) @ train.T).max(1)
    (O / "local").mkdir(parents=True, exist_ok=True)
    np.savez(O / "local/people.npz", bank=bank, fit=fit, y_bank=y_bank[:, use], y1=y1[:, use], y2=y2[:, use], names=np.array([*FOUR, *(c for c, _ in cols), *(f"{m}, head size out" for m in FOUR)])[use], families=np.array(["main"] * 4 + [f for _, f in cols] + ["adjusted"] * 4)[use],
             where=np.array([x[0] for x in new]), row=np.array([x[1] for x in new]), gap=gap, scanner_known=np.array([x[3] for x in new]), same=np.array([x[3] and x[4] for x in new]), split=np.array([x[5] for x in new]), twin=twin)
    both = np.isfinite(y1) & np.isfinite(y2)
    said = counts | {"new people read": len(new), "by measure": {m: int(both[:, j].sum()) for j, m in enumerate(FOUR)}, "all four": int(both[:, :4].all(1).sum()), "validation, test, outside": [sum(x[5] == s for x in new) for s in ("val", "test", "outside")],
                     "same scanner": int(sum(x[3] and x[4] for x in new)), "two years or more": int((np.abs(gap) >= 2).sum()), "near-twin among the training people": int((twin >= TWIN).sum()), "measures": int(use.sum())}
    (O / "people.json").write_text(json.dumps(said, indent=1))
    print("PEOPLE", json.dumps(said), flush=True)


def one(O, A, kind, seed):
    import export432 as E
    import torch
    import warm

    torch.set_num_threads(2)
    path = O / f"feat/{kind}{seed}.npz"
    if path.exists():
        return f"{kind}{seed} was there"
    ids, run = bank_ids(A), NETS[kind][0]
    with np.load(O / "local/people.npz") as d:
        bank, where, row = d["bank"], d["where"], d["row"]
    ends = np.cumsum([0] + [len(x) for x in ids])
    edge = np.load(A / "bank_n4_96/train_t1.npy", mmap_mode="r").shape[-1]
    w8 = E.shares(np.load(A / "stage212/parcels212.npz")["GEO256"])
    if kind == "u":
        weights = E.weights(A, "u", seed, 0, edge)
    else:
        s = torch.load(A / "runs" / run.format(seed) / f"model_{NETS[kind][1]:05d}.pt", map_location="cpu")
        if s["step"] != NETS[kind][1]:
            raise SystemExit(f"CHECK 1 FAILS: {kind}{seed}: a checkpoint of step {s['step']}")
        weights = [{k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)} for p in ("encoder.net.", "encoder_v1.net.")]

    def scans(v, part):
        """the scans of view v, in the order of the people table, in batches"""
        if part == "bank":
            files, at = [np.load(A / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in SPLITS], bank
            get = lambda i: files[(k := int(np.searchsorted(ends, i, "right")) - 1)][i - ends[k]]
        else:
            files = {w: np.load(A / f / f"visit{part}_{v}.npy", mmap_mode="r") for w, f in VISITS.items()}
            at, get = list(zip(where, row)), lambda i: files[i[0]][i[1]]
        for j in range(0, len(at), BATCH):
            yield torch.from_numpy(np.stack([np.asarray(get(i), np.float32) for i in at[j : j + BATCH]]))[:, None]

    got = {}
    for v, w in zip(VIEWS, weights):
        net = warm.FlatEncoder(1, edge, 512).net.eval()
        net.load_state_dict(w)
        with torch.no_grad():
            for part in ("bank", "1", "2"):
                eight, code = [], []
                for x in scans(v, part):
                    y = net[:4](x)
                    eight.append((y.flatten(2) @ w8.T).transpose(1, 2).flatten(1).numpy()), code.append(net[4:](y).numpy())
                got.setdefault(f"p8_{part}", []).append(np.concatenate(eight)), got.setdefault(f"code_{part}", []).append(np.concatenate(code))
    got = {k: np.stack(x) for k, x in got.items()}
    if not all(np.isfinite(x).all() for x in got.values()) or any(np.array_equal(x[0], x[1]) for x in got.values()):
        raise SystemExit(f"CHECK 1 FAILS: {kind}{seed} is not finite, or the same for both scans")
    if kind == "u":
        said = "untrained start"
    else:
        with np.load(A / NETS[kind][2] / "exports" / f"{run.format(seed)}_step{NETS[kind][1]:05d}.npz") as d:
            if not np.array_equal(np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS]), np.concatenate(ids)):
                raise SystemExit(f"CHECK 1 FAILS: the saved code of {kind}{seed} is of other people")
            old = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)
        far = np.abs(got["code_bank"] - old[:, bank]) / np.maximum(old.std(1, keepdims=True), 1e-12)
        ten = np.linspace(0, len(bank) - 1, 10).astype(int)
        gap = [float(far[:, ten].max()), float(far.max())]
        if not gap[1] <= TOL:
            raise SystemExit(f"CHECK 1 FAILS: {kind}{seed} gives its saved code only within {gap[1]:.1e} of a number's spread")
        said = f"saved code again within {gap[0]:.1e} (ten people), {gap[1]:.1e} (all 982) of a number's spread"
    later = A / f"stage432/{kind}{seed}.npz"  # stage 432's 8 mm layer of the same network, where it is there: said, not a check (nearly constant numbers differ by rounding)
    if kind in "sqtu" and later.exists():
        with np.load(later) as d:
            old = d["p8"]
        off = float((np.abs(got["p8_bank"] - old[:, bank]) / np.maximum(old.std(1, keepdims=True), 1e-3 * old.std())).max())
        said += f"; stage 432's 8 mm layer within {off:.1e}"
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **got)
    os.replace(new, path)
    return f"{kind}{seed} {said}"


def codes(O, A, jobs):
    from joblib import Parallel, delayed

    import export_visits as me

    (O / "feat").mkdir(exist_ok=True)
    for line in Parallel(n_jobs=jobs)(delayed(me.one)(O, A, k, s) for k in NETS for s in SEEDS):
        print(line, flush=True)
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("people", "codes"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    people(a.o, a.adni) if a.cmd == "people" else codes(a.o, a.adni, a.jobs)
    sys.exit(0)
