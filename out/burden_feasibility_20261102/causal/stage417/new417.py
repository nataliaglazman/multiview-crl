#!/usr/bin/env python3
"""Stage 417: do contrastive codes hold the small ventricles' own size in people from other studies, and an
autoencoder's not?

Saved networks, no training. The people are from SABRE, EPAD, PREVENT-AD and POPPY; none of these networks saw them. Sizes come
from GIF. Two ways of asking:
1. Take out of each size what the rest of the scan gives away, and read what is left from the code.
2. Cover the structure with the average one in every scan and see how much of the reading is lost.
Only group results go into result.json, rule.txt and the log.
"""
import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

import core410 as C

two = lambda x: (f"Right {x}", f"Left {x}")
PARTS = {
    "lateral ventricles": two("Lateral Ventricle"),
    "temporal horns": two("Inf Lat Vent"),
    "third ventricle": ("3rd Ventricle", "3rd Ventricle (Posterior part)"),
    "fourth ventricle": ("4th Ventricle",),
    "thalamus": two("Thalamus Proper"),
    "caudate": two("Caudate"),
    "putamen": two("Putamen"),
    "pallidum": two("Pallidum"),
    "hippocampus": two("Hippocampus"),
    "amygdala": two("Amygdala"),
    "brain stem": ("Brain Stem", "Pons"),
    "cerebellum": two("Cerebellum Exterior") + two("Cerebellum White Matter")
    + tuple(f"Cerebellar Vermal Lobules {x}" for x in ("I-V", "VI-VII", "VIII-X")),
}
NAMES, TEN = list(PARTS), 10  # the brain stem and the cerebellum are only taken out of the other ten
OUTSIDE = ("Non-Brain Outer Tissue", "NonBrain Low", "NonBrain Mid", "NonBrain High")
STUDIES, BIG = ("SABRE", "EPAD", "PREVENTAD", "POPPY"), 3  # POPPY is too small to be asked on its own
SMALL = [NAMES.index("third ventricle"), NAMES.index("fourth ventricle")]
SPLITS, SCANS = ("train", "val", "test"), ("t1", "flair")
START = time.time()


def say(*x):
    print(f"[{time.time() - START:6.0f} s]", *x, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- people and sizes


def volumes(root, key):
    """Volumes (ml) by structure from the one GIF file of this session, or None."""
    study, person, session = key.split("/")
    folder = Path(root) / study / "derivatives" / "GIF" / person / session
    files = [f for f in [*folder.glob("*_XML.xml"), *folder.glob("anat/*_XML.xml")] if f.stat().st_size > 1000]
    if len(files) != 1:
        return None
    return {i.findtext("name").strip(): float(i.findtext("volumeProb")) for i in ET.parse(files[0]).getroot().find("labels").iter("item")}


def people(ids, keep, root):
    """Rows in the bank, study, log sizes and log head size of everybody who can be used."""
    rows, study, size, head, lost = [], [], [], [], {"no file": 0, "a size is 0": 0, "far from the others": 0}
    for row in keep:
        name = ids[row].split("/")[0]
        if name not in STUDIES:
            continue
        v = volumes(root, ids[row])
        if v is None:
            lost["no file"] += 1
            continue
        s = np.array([sum(v[n] for n in names) for names in PARTS.values()])
        if not (s > 0).all():
            lost["a size is 0"] += 1
            continue
        rows.append(row), study.append(STUDIES.index(name)), size.append(s)
        head.append(sum(x for n, x in v.items() if n not in OUTSIDE))
    rows, study, size, head = np.array(rows), np.array(study), np.log(size), np.log(head)
    good = np.ones(len(rows), bool)
    for k in np.unique(study):  # a failed outline: more than five spreads from the middle of its study
        z = np.c_[size, head][study == k]
        q = np.percentile(z, [25, 50, 75], axis=0)
        good[study == k] = (np.abs(z - q[1]) <= 5 * (q[2] - q[0]) / 1.349).all(1)
    lost["far from the others"] = int((~good).sum())
    return rows[good], study[good], size[good], head[good], lost


def without(y, others, folds):
    """What is left of y when a straight line on the others is taken out (fitted on the other folds)."""
    out = np.zeros_like(y)
    for te in folds:
        fit = np.setdiff1d(np.arange(len(y)), te)
        out[te] = y[te] - others[te] @ np.linalg.lstsq(others[fit], y[fit], rcond=None)[0]
    return out


# ---------------------------------------------------------------- networks and pictures


def networks(plan, device):
    import warm

    nets = []
    for item in plan:
        model = warm.load_ae_run(item["run"], device)[1]
        for p in model.parameters():
            p.requires_grad_(False)
        nets.append((item["kind"], int(item["seed"]), [model.encoder, model.encoder_v1]))
    return nets


def pictures(path, rows):
    x = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.stack([np.asarray(x[r], np.float16) for r in rows]))


def rescale(x, inside):
    """Mean 0 and spread 1 inside each person's brain, 0 outside, as the bank does."""
    n, x = inside.sum(C.AXES, keepdim=True), x * inside
    m = x.sum(C.AXES, keepdim=True) / n
    s = ((x**2).sum(C.AXES, keepdim=True) / n - m**2).clamp(min=1e-12).sqrt()
    return (x - m) / s * inside


def encode(net, x, device, change=None, batch=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            b = x[i : i + batch].to(device).float()
            out.append(net((b if change is None else change(b))[:, None]).flatten(1).cpu())
    return torch.cat(out)


def loudest(x, count, device):
    """The loudest patterns of the training pictures: a code without any network."""
    x = x.to(device).reshape(len(x), -1).float()
    mean = x.mean(0)
    x -= mean
    w, Q = torch.linalg.eigh((x @ x.T).double())
    k = min(count, len(x) - 2)
    w, Q = w.flip(0)[:k], Q.flip(1)[:, :k]
    return mean, x.T @ (Q / w.sqrt()).float()


# ---------------------------------------------------------------- reading


def share(y, pred, weight, study=None):
    """R2 for each draw (row of weight) and target; within each study if study is given."""
    e, total = weight @ (y - pred) ** 2, 0
    for k in [None] if study is None else np.unique(study):
        w = weight if k is None else weight * (study == k)
        n = np.maximum(w.sum(1, keepdims=True), 1)
        total = total + w @ y**2 - (w @ y) ** 2 / n
    return 1 - e / total


def draws(study, count, seed=1):
    """How often each person is drawn, study by study."""
    g, w = np.random.default_rng(seed), np.zeros((count, len(study)))
    for k in np.unique(study):
        i = np.flatnonzero(study == k)
        w[:, i] = g.multinomial(len(i), np.full(len(i), 1 / len(i)), size=count)
    return w


def main():
    p = argparse.ArgumentParser()
    for k in ("bank", "extra", "keep", "gif", "places", "plan", "exports", "out", "rules"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--least", type=int, default=1000, help="stop if fewer people can be used")
    p.add_argument("--sizes-only", action="store_true", help="count the people and stop")
    p.add_argument("--covers", default=",".join(map(str, range(TEN))), help="structures to cover (fewer in a rehearsal)")
    a = p.parse_args()
    out, device = Path(a.out), torch.device(a.device)
    out.mkdir(parents=True, exist_ok=True)
    say("rules", digest(a.rules), "| script", digest(__file__), "| core", digest(C.__file__))

    # 1. people
    ids = np.load(Path(a.extra) / "train_ids.npy", allow_pickle=True).astype(str)
    rows, study, size, head, lost = people(ids, np.load(a.keep), a.gif)
    n, count = len(rows), {s: int((study == k).sum()) for k, s in enumerate(STUDIES)}
    say("people", n, count, "| left out", lost)
    assert n >= a.least and min(count[s] for s in STUDIES[:BIG]) >= 0.11 * a.least, "too few people"
    if a.sizes_only:
        return
    folds, where = C.fold_list(n), np.eye(len(STUDIES))[study]
    base = np.c_[head, where[:, np.array(list(count.values())) > 0]]
    whole = np.stack([without(size[:, s], base, folds) for s in range(TEN)], 1)
    own = np.stack([without(size[:, s], np.c_[np.delete(size, s, 1), base], folds) for s in range(TEN)], 1)

    # 2. networks: the codes of our own new people must be the saved ones
    plan, saved = json.loads(Path(a.plan).read_text()), json.loads(Path(a.exports).read_text())
    nets, bank, parity = networks(plan, device), Path(a.bank), {}
    names = [f"{k} s{s}" for k, s, _ in nets] + ["loudest patterns"]
    test = [pictures(bank / f"test_{k}.npy", range(len(np.load(bank / "test_ids.npy", allow_pickle=True)))) for k in SCANS]
    for (kind, seed, net), path in zip(nets, saved):
        if path:
            with np.load(path, allow_pickle=True) as z:
                old, spread = z["code_test"], z["code_train"].std(1, keepdims=True) + 1e-6
            got = np.stack([encode(net[m], test[m], device).numpy() for m in range(2)])
            parity[f"{kind} s{seed}"] = round(float((np.abs(old - got) / spread).max()), 5)
    say("largest difference from the saved codes, in spreads", parity)
    assert parity and max(parity.values()) < 0.05, "the codes are not the saved ones"

    # 3. codes, with every structure in place and with one structure covered by the average picture
    place, seen = 0, 0
    for f in sorted(Path(a.places).glob("moved_*.npz")):
        with np.load(f) as z:
            place, seen = place + z["maps"], seen + int(z["n"])
    near = C.blur(torch.as_tensor(place / seen, device=device), 2.5) > 0.02
    soft = (2 * C.blur(near.float(), 1.0)).clamp(0, 1)
    say("places of the structures from", seen, "people; voxels around each", near.sum((1, 2, 3)).tolist())
    x = [pictures(Path(a.extra) / f"train_{k}.npy", rows) for k in SCANS]
    off = max(float((rescale(b, (b != 0).float()) - b).abs().max()) for y in x for b in (y[i : i + 64].to(device).float() for i in range(0, n, 64)))
    say("scaling a picture again changes it by at most", round(off, 4))
    assert off < 0.05, "these pictures are not scaled like the bank's"
    trained = [i for i, (kind, _, _) in enumerate(nets) if kind != "untrained"]
    kernel = torch.zeros((2, TEN, n, n), dtype=torch.float64, device=device)  # rest of the scan, surroundings
    codes, covered, covers = {}, {}, [int(s) for s in a.covers.split(",")]
    for m in range(2):
        train = pictures(bank / f"train_{SCANS[m]}.npy", range(len(np.load(bank / "train_ids.npy", allow_pickle=True))))
        mean, loud = loudest(train, 512, device)
        average = mean.reshape(near.shape[1:])
        for i, (_, _, net) in enumerate(nets):
            codes[i, m] = encode(net[m], x[m], device)
        codes[len(nets), m] = encode(lambda b: (b.reshape(len(b), -1) - mean) @ loud, x[m], device)
        for s in covers:

            def cover(b):
                return rescale(b * (1 - soft[s]) + average * soft[s], (b != 0).float())

            for i in trained:
                covered[i, m, s] = encode(nets[i][2][m], x[m], device, cover)
        say(SCANS[m], "codes done")
        flat = x[m].reshape(n, -1)
        used = (flat != 0).any(0)
        flat = flat[:, used].to(device).float()
        flat -= flat.mean(0)
        used = used.to(device)
        full = (flat @ flat.T).double()
        for s in range(TEN):
            r = flat[:, near[s].reshape(-1)[used]]
            r = (r @ r.T).double()
            kernel[0, s] += full - r
            kernel[1, s] += r
        del flat, full, r, loud, mean
    kernel = kernel / kernel.diagonal(dim1=2, dim2=3).mean(2)[..., None, None]
    for i in range(len(names)):
        codes[i, 2] = torch.cat([codes[i, 0], codes[i, 1]], 1)  # both scans side by side

    # 4. what the rest of the scan gives away is taken out; can the rest be read at all, from the voxels around it?
    alphas, own_t = np.logspace(-3, 3, 13), C._t(own, device)
    left = torch.cat([own_t[:, [s]] - C.ridge_kernel(kernel[0, s], own_t[:, [s]], folds, alphas) for s in range(TEN)], 1)
    around = torch.cat([C.ridge_kernel(kernel[1, s], left[:, [s]], folds, alphas) for s in range(TEN)], 1)
    told = 1 - (left.var(0) / own_t.var(0)).cpu().numpy()
    y = {"own size": left.cpu().numpy(), "before the rest is taken out": own, "whole size": whole}
    target = C._t(np.concatenate(list(y.values()), 1), device)
    say("told by the rest of the scan", told.round(2))

    # 5. readings
    w = np.concatenate([np.ones((1, n)), draws(study, 2000)])  # the first row is everybody once
    r = {k: np.zeros((len(names), 3, len(w), TEN)) for k in y}
    by_study, lost_r = np.zeros((len(STUDIES), len(names), 3, len(w), TEN)), np.zeros((len(names), 2, len(w), TEN, TEN))
    for (i, m), c in codes.items():
        pred = C.read(C._t(c, device), target, folds).cpu().numpy()
        for j, k in enumerate(y):
            r[k][i, m] = share(y[k], pred[:, j * TEN : (j + 1) * TEN], w)
        for q in range(len(STUDIES)):
            by_study[q, i, m] = share(y["own size"], pred[:, :TEN], w * (study == q)) if count[STUDIES[q]] else 0
    for (i, m, s), c in covered.items():
        pred = C.read(C._t(c, device), C._t(whole, device), folds).cpu().numpy()
        lost_r[i, m, :, s] = r["whole size"][i, m] - share(whole, pred, w)
    say("readings done")
    control = share(y["own size"], around.cpu().numpy(), w)[0]
    result = verdict(names, r, by_study, lost_r, control)
    result.update(people=n, by_study=count, left_out=lost, parity=parity, told_by_the_rest=told.round(3).tolist(),
                  spread_own=y["own size"].std(0).round(3).tolist(), spread_whole=whole.std(0).round(3).tolist(), structures=NAMES[:TEN])
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "rule.txt").write_text("\n".join(result["lines"]) + "\n")
    print("\n".join(result["lines"]))
    say("CHECK COMPLETE")


def verdict(names, r, by_study, lost, control):
    """Every array has the networks first, then the scan (T1, FLAIR, both side by side), the draw (0 = everybody once) and
    the structure read; lost has T1 and FLAIR only, and the covered structure before the structure read."""
    kinds = [x.rsplit(" s", 1)[0] for x in names]
    of = lambda x, k: x[[i for i, q in enumerate(kinds) if q == k]].mean(0)  # three seeds
    apart = lambda x, k: of(x, k)[:2].mean(0)  # average of T1 and FLAIR
    together = lambda x, k: of(x, k)[2]
    span = lambda d: [round(float(v), 3) for v in np.percentile(d[1:], [2.5, 97.5])]
    show = lambda d: f"{d[0]:+.3f} [{span(d)[0]:+.3f}, {span(d)[1]:+.3f}]"
    own, out, lines, answer = r["own size"], {}, [], {}
    for way, view in (("one scan", apart), ("both scans side by side", together)):
        for rival in ("autoencoder", "tuned autoencoder"):
            good = []
            for s in SMALL:
                c, d = view(own, "contrastive")[:, s], view(own, rival)[:, s]
                lead, reads = c - d, of(own, "contrastive")[:, 0, s]
                by = [(view(x, "contrastive") - view(x, rival))[:, s] for x in by_study[:BIG]]
                each = [float(x[0]) for x in by]
                low = reads[:2].min() if way == "one scan" else reads[2]
                good.append(bool(low >= 0.10 and lead[0] >= 0.10 and span(lead)[0] > 0 and min(each) > 0))
                out[f"{way}, {rival}, {NAMES[s]}"] = {"contrastive": float(c[0]), "rival": float(d[0]), "lead": float(lead[0]), "interval": span(lead), "passes": good[-1],
                                                      "contrastive_t1_flair_both": reads.round(3).tolist(), "lead_by_study": {STUDIES[q]: [round(each[q], 3)] + span(by[q]) for q in range(BIG)},
                                                      "read_by_study": {STUDIES[q]: [round(float(view(by_study[q], k)[0, s]), 3) for k in ("contrastive", rival)] for q in range(BIG)}}
                lines.append(f"own size, {way}, {NAMES[s]}: contrastive {c[0]:.3f}, {rival} {d[0]:.3f}, lead {show(lead)} (.10 needed), by study "
                             + ", ".join(f"{STUDIES[q]} {each[q]:+.2f}" for q in range(BIG)))
            answer[f"{way}, {rival}"] = "HOLDS" if all(good) else ("PARTLY" if any(good) else "DOES NOT HOLD")
    if control[SMALL].min() < 0.20:
        answer = {k: "CAN'T TELL" for k in answer}
    clear = all(v == "HOLDS" for v in answer.values())
    for rival in ("autoencoder", "tuned autoencoder"):
        good, steady = [], []
        for s in SMALL:
            c, d = apart(lost, "contrastive")[:, s], apart(lost, rival)[:, s]  # draw, structure read
            more, rest = c[:, s] - d[:, s], [t for t in range(TEN) if t != s]
            others = [float(c[0, rest].mean()), float(d[0, rest].mean())]
            steady.append(max(map(abs, others)) <= 0.03)
            good.append(bool(more[0] >= 0.05 and span(more)[0] > 0))
            out[f"covered, {rival}, {NAMES[s]}"] = {"contrastive": float(c[0, s]), "rival": float(d[0, s]), "more": float(more[0]), "interval": span(more), "passes": good[-1], "other_nine": others}
            lines.append(f"{NAMES[s]} covered: the reading of its whole size falls by {c[0, s]:.3f} (contrastive) and {d[0, s]:.3f} ({rival}), {show(more)} more (.05 needed); "
                         f"the other nine fall by {others[0]:.3f} and {others[1]:.3f} on average")
        answer[f"covered, {rival}"] = "CAN'T TELL" if not all(steady) else ("YES" if all(good) else ("PARTLY" if any(good) else "NO"))
    head = [f"STAGE 417, main question (T1 and FLAIR read apart, autoencoder with the same settings): {answer['one scan, autoencoder']}",
            f"against the tuned autoencoder: {answer['one scan, tuned autoencoder']}",
            f"with both scans side by side: {answer['both scans side by side, autoencoder']} (tuned: {answer['both scans side by side, tuned autoencoder']})",
            f"a clear edge (all four hold): {'YES' if clear else 'NO'}",
            f"second question, is it the ventricle itself: {answer['covered, autoencoder']} (tuned: {answer['covered, tuned autoencoder']})",
            f"own size read from the voxels around it: third {control[SMALL[0]]:.2f}, fourth {control[SMALL[1]]:.2f} (.20 needed)"]
    tables = {}
    for k in dict.fromkeys(kinds):
        tables[k] = {t: of(v, k)[:, 0].round(3).tolist() for t, v in r.items()}
        for t in r:
            for m, scan in enumerate(("T1", "FLAIR", "both")):
                lines.append(f"{k}, {t}, {scan}: " + ", ".join(f"{NAMES[s]} {tables[k][t][m][s]:.2f}" for s in range(TEN)))
        if k not in ("untrained", "loudest patterns"):
            tables[k]["lost when covered"] = apart(lost, k)[0].round(3).tolist()  # covered, read
            lines.append(f"{k}, whole size falls when the structure itself is covered: " + ", ".join(f"{NAMES[s]} {tables[k]['lost when covered'][s][s]:.2f}" for s in range(TEN)))
    seeds = {x: {t: v[i, :, 0].round(3).tolist() for t, v in r.items()} for i, x in enumerate(names)}
    return {"answer": answer, "clear_edge": clear, "lines": head + lines, "main": out, "control": control.round(3).tolist(), "tables": tables, "seeds": seeds}


if __name__ == "__main__":
    main()
