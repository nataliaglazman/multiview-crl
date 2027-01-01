#!/usr/bin/env python3
"""Stage 410: does the check that changes a scan hold for real brain measures?

One structure at a time is made a little larger and a little smaller in scans of people no network saw.
From how far the code moves, and how much codes differ between people, the script writes down how well the
usual reader should tell that structure's own size. Only then are the FreeSurfer sizes of the scored
people used. No training. Only group results go into the files that leave the cluster.
"""
import argparse
import csv
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

import core410 as C

NAMES = ["lateral ventricles", "temporal horns", "third ventricle", "fourth ventricle", "thalamus", "caudate",
         "putamen", "pallidum", "hippocampus", "amygdala", "brain stem", "cerebellum"]
LABELS = [(51, 52), (49, 50), (4,), (11,), (59, 60), (36, 37), (57, 58), (55, 56), (47, 48), (31, 32), (35,),
          (38, 39, 40, 41, 71, 72, 73)]
CODES = [("ST37SV", "ST96SV"), ("ST30SV", "ST89SV"), ("ST127SV",), ("ST9SV",), ("ST61SV", "ST120SV"),
         ("ST16SV", "ST75SV"), ("ST53SV", "ST112SV"), ("ST42SV", "ST101SV"), ("ST29SV", "ST88SV"),
         ("ST12SV", "ST71SV"), ("ST1SV",), ("ST17SV", "ST76SV", "ST18SV", "ST77SV")]
TEN = 10  # the brain stem and the cerebellum lie at the cut edge of the brain: held still, not scored
SPLITS, SCANS = ("train", "val", "test"), ("t1", "flair")
START = time.time()


def say(*x):
    print(f"[{time.time() - START:6.0f} s]", *x, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- scans, maps, networks


class Bank:
    def __init__(self, folder, device):
        folder = Path(folder)
        self.device = device
        parts = [[np.load(folder / f"{s}_{k}.npy", mmap_mode="r") for s in SPLITS] for k in SCANS]
        self.n = [len(x) for x in parts[0]]
        self.ids = np.concatenate([np.load(folder / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
        self.x = [torch.from_numpy(np.concatenate([np.asarray(p, dtype=np.float16) for p in q])) for q in parts]
        self.res = self.x[0].shape[-1]

    def get(self, m, rows):
        return self.x[m][torch.as_tensor(np.atleast_1d(rows))].to(self.device).float()


def to_bank(lab, res, device):
    """Share of each bank voxel that belongs to each structure, from a 1 mm label map (adni_bank.block_mean with
    k = 2 and a full mask, then centre_box)."""
    lab = torch.from_numpy(lab.astype(np.int16)).to(device)
    lab = lab[tuple(slice(0, n // 2 * 2) for n in lab.shape)]

    def small(x):
        x = torch.nn.functional.avg_pool3d(x.float()[None, None], 2)[0, 0]
        out = torch.zeros((res,) * 3, device=device)
        src, dst = [], []
        for n in x.shape:
            a = abs(n - res) // 2
            src.append(slice(a, a + res) if n >= res else slice(0, n))
            dst.append(slice(0, res) if n >= res else slice(a, a + n))
        out[tuple(dst)] = x[tuple(src)]
        return out

    inside = [torch.isin(lab, torch.tensor(c, dtype=torch.int16, device=device)) for c in LABELS]
    return torch.stack([small(x) for x in inside]), small(lab != 0)


def load_map(folder, name, res, device):
    """The map of one person on the bank's grid, or None if it can't be used."""
    path = Path(folder) / name / f"{name}_seg.nii.gz"
    if not path.is_file():
        return None
    image = nib.as_closest_canonical(nib.load(str(path)))
    if image.shape != (181, 217, 181) or not np.allclose(np.abs(np.diag(image.affine)[:3]), 1, atol=1e-3):
        return None
    if not np.allclose(image.affine[:3, 3], (-90, -126, -72), atol=1.01):
        return None
    return to_bank(np.asarray(image.dataobj), res, device)


def networks(plan, device):
    """plan: list of {kind, seed, run}. The code is the plain output of the last linear layer."""
    import warm

    nets = []
    for item in plan:
        model = warm.load_ae_run(item["run"], device)[1]
        for p in model.parameters():
            p.requires_grad_(False)
        nets.append((item["kind"], int(item["seed"]), [model.encoder, model.encoder_v1]))
    return nets


# ---------------------------------------------------------------- sizes


def table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def day_of(x):
    x = (x or "").strip()
    if re.match(r"\d{4}-\d\d-\d\d", x):
        return np.datetime64(x[:10])
    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", x)
    return np.datetime64(f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}") if m else None


def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def columns(path):
    """Position of each structure's FreeSurfer volumes among the 253 columns of people.npz."""
    names = json.loads(Path(path).read_text())
    if isinstance(names, dict):
        lists = [v for v in names.values() if isinstance(v, (list, dict)) and len(v) == 253]
        names = list(lists[0]) if lists else list(names)
    where = defaultdict(list)
    for i, n in enumerate(names):
        for code in set(re.findall(r"ST\d+[A-Z]{2}", json.dumps(n))):
            where[code].append(i)
    out = []
    for codes in CODES:
        hits = [where[c] for c in codes]
        assert all(len(h) == 1 for h in hits), (codes, hits)
        out.append([h[0] for h in hits])
    return out


def volumes(exams, info, codes=CODES):
    """Raw volumes (people, structures) from the exam that anchors.csv names, the latest run of FreeSurfer 7."""
    exam = {}
    for r in exams:
        if str(r["FSVER"]).startswith("7"):
            i = int(float(r["IMAGEUID"]))
            if i not in exam or r["RUNDATE"] > exam[i]["RUNDATE"]:
                exam[i] = r
    mine = [exam[int(float(r["fs_imageuid"]))] for r in info]
    assert all(e["PTID"] == r["subject"] for e, r in zip(mine, info)), "an exam of another person"
    return np.array([[sum(number(e[c]) for c in cc) for cc in codes] for e in mine])


class Sizes:
    """Log sizes of the 12 structures and what is left of each after the other eleven, head size, field
    strength and FreeSurfer version. All rules are fitted on measured people from training."""

    def __init__(self, people, measures, anchors, freesurfer, ids):
        with np.load(people, allow_pickle=False) as p:
            y, self.rows, self.held = p["y"], p["rows"].astype(int), p["held"].astype(bool)
        rows = {r["subject"]: r for r in table(anchors)}
        info = [rows[i] for i in ids[self.rows]]
        head = np.array([number(r["icv"]) for r in info])
        self.log = np.log(volumes(table(freesurfer), info))
        assert np.isfinite(self.log).all(), "a size is missing"
        self.same_rows(y, columns(measures), table(freesurfer), info, head)
        self.no_head = int(np.isnan(head).sum())
        head[np.isnan(head)] = np.nanmedian(head[~self.held])
        kind = np.array([f"{r['field_strength']}|{r['fsver']}" for r in info])
        kinds, counts = np.unique(kind[~self.held], return_counts=True)
        self.kinds = [k for k, c in zip(kinds, counts) if c >= 10]
        self.log_head = np.log(head)
        self.tech = np.stack([kind == k for k in self.kinds], 1).astype(float)
        fit = ~self.held
        self.beta = []
        for s in range(len(NAMES)):
            self.beta.append(np.linalg.lstsq(self.design(s)[fit], self.log[fit, s], rcond=None)[0])
        self.own_fit = np.stack([self.log[fit, s] - self.design(s)[fit] @ b for s, b in enumerate(self.beta)], 1)
        self.spread = self.own_fit.std(0)
        self.repeat(table(freesurfer), set(ids[self.rows[self.held]]))

    def same_rows(self, y, where, exams, info, head):
        """people.npz holds, for each volume v, log(1 + v) without what a line in log head size gives, scaled. Checked in
        people from training: every column must be exactly such a mix of the raw volume read here and head size."""
        fit, worst = ~self.held, 0.0
        for codes, cols in zip(CODES, where):
            for code, c in zip(codes, cols):
                v = volumes(exams, info, [(code,)])[fit, 0]
                X = np.c_[np.ones(fit.sum()), np.log1p(v), np.log(head[fit])]
                worst = max(worst, float(np.abs(y[fit, c] - X @ np.linalg.lstsq(X, y[fit, c], rcond=None)[0]).max()))
        say("raw volumes against people.npz in training people: largest difference", f"{worst:.1e}", "of a spread")
        assert worst < 1e-3, "the volumes are not from the exams that people.npz used"

    def design(self, s):
        return np.c_[np.delete(self.log, s, 1), self.log_head, self.tech, np.ones(len(self.log))]

    def own_held(self):
        """Opens the sizes of the scored people."""
        return np.stack([self.log[self.held, s] - self.design(s)[self.held] @ b for s, b in enumerate(self.beta)], 1)

    def repeat(self, exams, scored):
        """FreeSurfer's own noise in each own part, from people who are not scored and have two scans on one day
        (or, if there are fewer than 60, two exams at most 200 days apart), same field strength and version."""
        by = defaultdict(list)
        for r in exams:
            if r["PTID"] in scored or "fail" in (r.get("OVERALLQC") or "").lower():
                continue
            v = np.array([sum(number(r.get(c)) for c in cc) for cc in CODES] + [number(r.get("ST10CV"))])
            if np.isfinite(v).all() and (v > 0).all():
                by[r["PTID"], r["FIELD_STRENGTH"], r["FSVER"]].append((day_of(r["EXAMDATE"]), r["IMAGEUID"], np.log(v)))
        for limit in (0, 200):
            pairs = []
            for group in by.values():
                group = sorted((g for g in group if g[0] is not None), key=lambda g: (g[0], g[1]))
                for a, b in zip(group, group[1:]):
                    if a[1] != b[1] and (b[0] - a[0]).astype(int) <= limit and np.abs(a[2] - b[2]).max() > 0:
                        pairs.append(b[2] - a[2])
                        break
            if len(pairs) >= 60:
                break
        self.pairs, self.pairs_days = len(pairs), limit
        d = np.array(pairs)
        change = np.stack([d[:, s] - np.c_[np.delete(d[:, :12], s, 1), d[:, 12]] @ self.beta[s][:12] for s in range(12)], 1)
        q = np.percentile(change, [15.87, 84.13], axis=0)  # robust: a failed pair must not count as noise
        self.noise = (q[1] - q[0]) / 2 / np.sqrt(2)


def rest_of_the_scan(bank, sizes, near, device):
    """Products between the measured people from both scans, without the voxels near each structure."""
    n, rows = len(sizes.rows), sizes.rows
    K = torch.zeros((TEN, n, n), dtype=torch.float64, device=device)
    for m in range(2):
        x = bank.x[m][torch.as_tensor(rows)].to(device).reshape(n, -1).float()
        x -= x.mean(0)
        full = (x @ x.T).double()
        for s in range(TEN):
            r = x[:, near[s].reshape(-1)]
            K[s] += full - (r @ r.T).double()
        del x
    return K / K.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]


def without_rest(K, own, folds):
    """What is left of each own part when everything the rest of the two scans tells is taken out."""
    out = torch.zeros_like(own)
    for s in range(TEN):
        out[:, s : s + 1] = own[:, s : s + 1] - C.ridge_kernel(K[s], own[:, s : s + 1], folds, np.logspace(-3, 3, 13))
    return out


# ---------------------------------------------------------------- main


def patterns(bank, count, device):
    """The loudest patterns of the training pictures: a code without any network."""
    out = []
    for m in range(2):
        x = bank.x[m][: bank.n[0]].to(device).reshape(bank.n[0], -1).float()
        mean = x.mean(0)
        x -= mean
        w, Q = torch.linalg.eigh((x @ x.T).double())
        k = min(count, bank.n[0] - 2)
        w, Q = w.flip(0)[:k], Q.flip(1)[:, :k]
        out.append((mean, (x.T @ (Q / w.sqrt()).float())))
        del x
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ("bank", "segs", "people", "measures", "anchors", "freesurfer", "plan", "out", "rules"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--exports", default="", help="saved codes for the parity check: JSON list of files in plan's order")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="only this many changed people (rehearsal)")
    p.add_argument("--least", type=int, default=100, help="stop if fewer people can be changed")
    a = p.parse_args()
    out, device = Path(a.out), torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    say("rules", digest(a.rules), "| script", digest(__file__), "| core", digest(C.__file__))
    bank = Bank(a.bank, device)
    total, first_new = sum(bank.n), bank.n[0]
    say("people", bank.n, "| voxels a side", bank.res)

    # 1. sizes of measured people from training, and FreeSurfer's own noise
    sizes = Sizes(a.people, a.measures, a.anchors, a.freesurfer, bank.ids)
    fit, held = np.flatnonzero(~sizes.held), np.flatnonzero(sizes.held)
    assert (sizes.rows[fit] < first_new).all() and (sizes.rows[held] >= first_new).all()
    say("measured", len(fit), "from training,", len(held), "scored | without head size", sizes.no_head, "| repeat pairs", sizes.pairs,
        "at most", sizes.pairs_days, "days apart")

    # 2. codes of everybody
    plan = json.loads(Path(a.plan).read_text())
    nets, base = networks(plan, device), out / "base.npz"
    loud = patterns(bank, 512, device)
    names = [f"{k} s{s}" for k, s, _ in nets] + ["patterns"]

    def encode(m, x):
        with torch.no_grad():
            got = [net[m](x[:, None]).flatten(1) for _, _, net in nets]
            return got + [(x.reshape(len(x), -1) - loud[m][0]) @ loud[m][1]]

    if base.is_file():
        with np.load(base) as z:
            codes = [z[f"c{i}"] for i in range(len(names))]
    else:
        codes = [np.zeros((2, total, c.shape[1]), np.float32) for c in encode(0, bank.get(0, [0]))]
        for m in range(2):
            for i in range(0, total, 64):
                rows = np.arange(i, min(i + 64, total))
                for c, got in zip(codes, encode(m, bank.get(m, rows))):
                    c[m, rows] = got.cpu().numpy()
        np.savez(base, **{f"c{i}": c for i, c in enumerate(codes)})
    say("codes of", len(names), "models")
    parity = {}
    if a.exports:
        for name, c, path in zip(names, codes, json.loads(Path(a.exports).read_text())):
            if path:
                with np.load(path, allow_pickle=True) as z:
                    old = np.concatenate([z[f"code_{s}"] for s in SPLITS], 1)
                parity[name] = float((np.abs(old - c) / (old.std(1, keepdims=True) + 1e-6)).max())
        say("largest difference from the saved codes, in spreads", {k: round(v, 4) for k, v in parity.items()})
        assert max(parity.values()) < 0.05, "the codes are not the saved ones"

    # 3. maps: usable if they fit the scan, and labels checked against FreeSurfer in measured people from training
    def usable(row):
        got = load_map(a.segs, bank.ids[row], bank.res, device)
        if got is None:
            return None
        M, any_label = got
        brain = bank.get(0, row)[0] != 0
        lab = any_label >= 0.5
        dice = 2 * float((lab & brain).sum()) / max(float(lab.sum() + brain.sum()), 1)
        return M if dice >= 0.80 and float(M.sum((1, 2, 3)).min()) >= 5 else None

    check, order = [], np.random.default_rng(0).permutation(fit)
    for j in order:
        M = usable(sizes.rows[j])
        if M is not None:
            check.append(np.r_[M.sum((1, 2, 3)).cpu().numpy() * 8, np.exp(sizes.log[j])])
        if len(check) == 120:
            break
    check = np.log(np.array(check))
    agree = [float(np.corrcoef(check[:, s], check[:, 12 + s])[0, 1]) for s in range(12)]
    ratio = [float(np.exp(np.median(check[:, s] - check[:, 12 + s]))) for s in range(12)]
    say("maps against FreeSurfer in", len(check), "training people: correlation", np.round(agree, 2), "size ratio", np.round(ratio, 2))
    fits = sum(0.4 < q < 2.5 for q in ratio[:TEN])
    assert np.median(agree[:TEN]) > 0.6 and fits >= 8, "the labels do not name these structures"

    # 4. change one structure at a time, half a spread up and down
    step = torch.tensor(sizes.spread[:TEN] / 2, dtype=torch.float32, device=device)[:, None, None, None]
    new = np.arange(first_new, total)
    mean_map, moved, change, skipped, chunk = 0, [[] for _ in names], [], 0, 30
    for i in range(0, len(new), chunk):
        piece = out / f"moved_{i // chunk:02d}.npz"
        if not piece.is_file():
            D, size, maps, bad = [[] for _ in names], [], np.zeros((TEN,) + (bank.res,) * 3, np.float32), 0
            for row in new[i : i + chunk]:
                M = usable(row)
                if M is None:
                    continue
                U, _ = C.flows(M)
                if not torch.isfinite(U).all() or float((U[:TEN] * step[:, None]).abs().max()) > 1.5:
                    bad += 1
                    continue
                each, picture = [[] for _ in names], []
                for m in range(2):
                    x = bank.get(m, row)[0]
                    brain = (x != 0).float()
                    d = C.shift(x, brain, U[:TEN]) * step
                    both = C.rescale(torch.cat([x + d, x - d]), brain)
                    for e, c in zip(each, encode(m, both)):
                        e.append((c[:TEN] - c[TEN:]).cpu().numpy())
                    picture.append(((both[:TEN] - both[TEN:]) ** 2).sum((1, 2, 3)).cpu().numpy())
                for q, e in zip(D, each):
                    q.append(np.stack(e))
                size.append(np.stack(picture))
                maps += M[:TEN].cpu().numpy()
            np.savez(piece, n=len(size), bad=bad, maps=maps, picture=np.array(size), **{f"d{k}": np.array(q, np.float32) for k, q in enumerate(D)})
        with np.load(piece) as z:
            skipped += int(z["bad"])
            if int(z["n"]):
                mean_map = mean_map + z["maps"]
                change.append(z["picture"])
                for k in range(len(names)):
                    moved[k].append(z[f"d{k}"])
        if a.limit and sum(len(c) for c in change) >= a.limit:
            break
    moved, change = [np.concatenate(q) for q in moved], np.concatenate(change)  # (people, scan, structure, p)
    count = len(change)
    say("scans changed for", count, "people |", skipped, "left out because a change was too large")
    assert count >= a.least, "too few people can be changed"

    # 5. how much of each own part nothing else in the scans tells: spread, from training people only
    near = C.blur(torch.as_tensor(mean_map / count, device=device), 2.5) > 0.02
    K = rest_of_the_scan(bank, sizes, near, device)
    inner = torch.as_tensor(fit, device=device)
    left = without_rest(K[:, inner][:, :, inner], C._t(sizes.own_fit[:, :TEN], device), C.fold_list(len(fit)))
    pure = left.std(0).cpu().numpy()
    true = np.clip(pure**2 - sizes.noise[:TEN] ** 2, 0, None)
    say("spread of the own part (log size)", np.round(sizes.spread[:TEN], 3), "| not told by the rest", np.round(pure, 3), "| FreeSurfer noise",
        np.round(sizes.noise[:TEN], 3))

    # 6. the forecast, written down before any size of a scored person is used
    folds, is_held = C.fold_list(len(sizes.rows)), sizes.held
    scale = true / pure / sizes.spread[:TEN]
    forecast = np.zeros((len(names), 2, TEN))
    for k in range(len(names)):
        for m in range(2):
            X = C._t(codes[k][m][sizes.rows], device)
            forecast[k, m] = C.forecast(X, C._t(moved[k][:, m] * scale[None, :, None], device), folds, is_held).cpu().numpy()
    forecast = np.minimum(forecast, true / pure**2)  # no reader can tell FreeSurfer's noise
    before = {"names": names, "structures": NAMES[:TEN], "forecast": forecast.round(4).tolist(), "people_changed": count, "spread": sizes.spread.round(4).tolist(),
              "pure": pure.round(4).tolist(), "noise": sizes.noise.round(4).tolist(), "loudness": np.sqrt(change.mean(0)).round(3).tolist()}
    (out / "forecast.json").write_text(json.dumps(before))
    say("FORECAST WRITTEN", time.strftime("%F %T"), digest(out / "forecast.json"))

    # 7. only now the sizes of the scored people
    own = np.zeros((len(sizes.rows), TEN))
    own[fit], own[held] = sizes.own_fit[:, :TEN], sizes.own_held()[:, :TEN]
    own = C._t(own, device)
    target = torch.cat([without_rest(K, own, folds), own], 1)
    h = torch.as_tensor(held, device=device)
    draws = np.random.default_rng(1).integers(0, len(held), (1000, len(held)))
    reading, again = np.zeros((len(names), 2, 2 * TEN)), np.zeros((1000, len(names), 2, TEN))
    for k in range(len(names)):
        for m in range(2):
            pred = C.read(C._t(codes[k][m][sizes.rows], device), target, folds)
            y, q = target[h], pred[h]
            reading[k, m] = C.r2(y, q).cpu().numpy()
            y, q = y[:, :TEN].cpu().numpy(), q[:, :TEN].cpu().numpy()
            for b, i in enumerate(draws):
                again[b, k, m] = 1 - ((y[i] - q[i]) ** 2).sum(0) / ((y[i] - y[i].mean(0)) ** 2).sum(0)
    told = 1 - (target[h][:, :TEN].var(0) / target[h][:, TEN:].var(0)).cpu().numpy()
    result = {"people": {"fitted": len(fit), "scored": len(held), "changed": count, "left_out": skipped, "map_check": len(check), "repeat_pairs": sizes.pairs,
                         "repeat_days": sizes.pairs_days, "without_head_size": sizes.no_head},
              "names": names, "structures": NAMES[:TEN], "forecast": forecast.round(4).tolist(), "reading": reading[:, :, :TEN].round(4).tolist(),
              "reading_own": reading[:, :, TEN:].round(4).tolist(), "told_by_the_rest": told.round(3).tolist(), "maps_agree": np.round(agree, 3).tolist(),
              "maps_ratio": np.round(ratio, 3).tolist(), "parity": parity, "loudness": before["loudness"], "spread": before["spread"], "pure": before["pure"], "noise": before["noise"],
              "forecast_sha256": digest(out / "forecast.json")}
    result["verdict"] = verdict(names, forecast, reading[:, :, :TEN], again, np.array(before["loudness"]))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "rule.txt").write_text("\n".join(result["verdict"]["lines"]) + "\n")
    print("\n".join(result["verdict"]["lines"]))
    say("CHECK COMPLETE")


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def verdict(names, forecast, reading, again, loud):
    kinds = [n.rsplit(" s", 1)[0] for n in names]
    group = lambda x, k: np.mean([x[..., i, :, :] for i, n in enumerate(kinds) if n == k], 0)
    trained = ["contrastive", "autoencoder"]
    f = np.stack([group(forecast, k) for k in trained])  # model, scan, structure
    r = np.stack([group(reading, k) for k in trained])
    b = np.stack([group(again, k) for k in trained], 1)  # draw, model, scan, structure
    corr = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    gap = lambda x, y: float(np.abs(x - y).mean())
    main = {"r": corr(f, r), "gap": gap(f, r), "signed": float((f - r).mean()), "gap_flat": gap(np.full_like(r, r.mean()), r)}
    boot = np.array([[corr(f, x), gap(f, x)] for x in b])
    g = np.random.default_rng(2)
    chance = np.array([corr(f[:, :, g.permutation(f.shape[-1])], r) for _ in range(5000)])
    side = (f >= 0.10) == (r >= 0.10)
    readable = int((r.max((0, 1)) >= 0.10).sum())
    out = {"main": main, "r_interval": np.percentile(boot[:, 0], [2.5, 97.5]).round(3).tolist(), "gap_interval": np.percentile(boot[:, 1], [2.5, 97.5]).round(3).tolist(),
           "chance": float((chance >= main["r"]).mean()), "same_side": int(side.sum()), "points": int(side.size), "readable": readable,
           "rank": corr(np.stack([rank(x) for x in f.reshape(4, -1)]), np.stack([rank(x) for x in r.reshape(4, -1)])),
           "rank_loudness": corr(np.stack([rank(x) for x in np.concatenate([loud, loud])]), np.stack([rank(x) for x in r.reshape(4, -1)]))}
    for k in dict.fromkeys(kinds):
        x, y = group(forecast, k), group(reading, k)
        out[k] = {"r": corr(x, y), "gap": gap(x, y), "forecast": x.round(3).tolist(), "reading": y.round(3).tolist()}
    can_tell = readable >= 2
    passes = main["r"] >= 0.70 and main["gap"] <= min(0.10, main["gap_flat"]) and out["chance"] < 0.05
    out["answer"] = "CAN'T TELL" if not can_tell else ("HOLDS" if passes else "DOES NOT HOLD")
    out["lines"] = [f"STAGE 410: {out['answer']}",
                    f"structures whose own part some trained network's code tells (reading .10 or more): {readable} of {f.shape[-1]} (2 needed)",
                    f"forecast against reading over {side.size} points: r {main['r']:.3f} {out['r_interval']} (.70 needed), average gap {main['gap']:.3f} {out['gap_interval']} (.10 allowed, and less than the {main['gap_flat']:.3f} of giving every structure the average reading), forecast minus reading {main['signed']:+.3f}",
                    f"chance of such an r when structures are shuffled: {out['chance']:.4f} (below .05 needed)",
                    f"same side of .10: {out['same_side']} of {out['points']}",
                    f"order of the structures: forecast {out['rank']:.2f}, how strongly the picture changes {out['rank_loudness']:.2f}"]
    for k in dict.fromkeys(kinds):
        out["lines"].append(f"{k}: r {out[k]['r']:.2f}, gap {out[k]['gap']:.3f}")
        for m, scan in enumerate(("T1", "FLAIR")):
            pair = [f"{NAMES[j]} {out[k]['forecast'][m][j]:.2f}/{out[k]['reading'][m][j]:.2f}" for j in range(f.shape[-1])]
            out["lines"].append(f"  {scan}, forecast/reading: " + ", ".join(pair))
    return out


if __name__ == "__main__":
    main()
