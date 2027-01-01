"""Stage 304, the bias test (rules R1 to R3 in causal/stage304/NOTES.md, written before this code or any result). One real brain measure
drives a simulated treatment and a simulated outcome, so it is the only confounder and the true effect is 1. Adjust for a learned code
instead of the measure: how much bias is left, and is it price x unread share? Stage 281's people, measures, folds, resamples and reader.
Nothing is trained. Group results only: bias, reads and their resamples; no subject ID, no per-person value.

  python bias304.py part OUT.npz --set best|two|ucd --how both|T1|FLAIR --code R|A|image|true|R256|A256|R128|A128 --measures F
      [--chunk I/N] [--image CACHE] <stage 281's input flags>                                            # cluster
  python bias304.py join OUT.json --parts DIR --measures F --ref281 F --refq F --refw F                  # cluster
  python bias304.py rule OUT.json [--out TXT]
"""

import argparse
import json
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import both304 as B
import core281 as C
import score281 as S

K = 100  # simulated studies per measure
VENT = "ST96SV"  # right lateral ventricle
CLEAR, SIZE, COSTS = 0.10, 0.05, 0.06  # margins of R1, R2 and R3 (R3's was .03; gate 4 raised it before the job)
NAMES = {"R": "contrastive", "A": "autoencoder", "image": "the scan's 64 patterns", "R256": "contrastive, 256 units", "A256": "autoencoder, 256 units",
         "R128": "contrastive, 128 units", "A128": "autoencoder, 128 units"}
JOBS = ([("best", "both", c) for c in ("R", "A", "image", "true")] + [("two", h, c) for h in C.VIEWS for c in ("R", "A", "image")]
        + [("ucd", "both", c) for c in ("R", "A", "image")] + [("two", "both", c) for c in ("R256", "A256", "R128", "A128")])


def reader(x_fit, x_held, y_fit):
    """Stage 281's kernel readout on its wide grid. Its linear readout is not used here, so it is not fitted."""
    import panel_check
    import score260

    g = score260.GRIDS["wide"]
    kern = panel_check.LooKernel(x_fit, x_held, gammas=g["gammas"], alphas=g["alphas"])
    p = score260.kprime_columns(kern, y_fit, g["ridge"])[0]
    return {"linear": p, "kernel": p}


def studies(m, name, k=K):
    """k studies on one measure m (n,): (treatment, outcome), each (n, k). The draws depend on the measure's name alone, so every code
    meets the same studies."""
    r = np.random.default_rng([304, zlib.crc32(name.encode())])
    a = (r.random((len(m), k)) < 0.1 + 0.8 / (1 + np.exp(-m[:, None]))).astype(np.float64)
    return a, m[:, None] + a + r.standard_normal((len(m), k))


def weights(n, seed):
    """(1 + resamples, n): how often each held-out person counts. Row 0 is everyone once, the rest are stage 281's resamples."""
    import adni_anchors as A

    return np.vstack([np.ones(n), [np.bincount(i, minlength=n) for i in A.boot_indices(n, seed=seed)]]).astype(np.float64)


def left(w, a, y):
    """Bias left: the slope of what is left of the outcome on what is left of the treatment, minus the true effect."""
    return (w @ (a * y)) / (w @ (a * a)) - 1


def price(w, a, y):
    """Bias with nothing adjusted."""
    s = w.sum(1)[:, None]
    ma, my = (w @ a) / s, (w @ y) / s
    return ((w @ (a * y)) / s - ma * my) / ((w @ (a * a)) / s - ma**2) - 1


def unread(w, m, p):
    """1 - R2 of the measure read from the code."""
    return (w @ (m - p) ** 2) / (w @ m**2 - (w @ m) ** 2 / w.sum(1)[:, None])


def estimate(blocks, m, names, held, seed, k=K):
    """blocks: {label: (n, units)}, or None for the true measure itself. m (n, measures) is scaled here. Returns price (1 + resamples,
    measures) and, per label, bias and unread share in the same shape (row 0: the 272 as they are)."""
    import code_to_code as T

    m = (m - m.mean(0)) / m.std(0)
    n, q = m.shape
    drawn = [studies(m[:, j], names[j], k) for j in range(q)]
    a, y = (np.hstack([d[i] for d in drawn]) for i in (0, 1))
    w, folds = weights(int(held.sum()), seed), T.fold_list(n)
    mean = lambda x: x.reshape(len(w), q, k).mean(2)
    out = {"price": mean(price(w, a[held], y[held])), "bias": {}, "unread": {}}
    if blocks is None:
        parts = []
        for j in range(q):
            c = slice(j * k, (j + 1) * k)
            _, p = C.cross_predict(m[:, [j]], np.hstack([m[:, [j]], a[:, c], y[:, c]]), folds, reader)
            parts.append(p["kernel"])
        fits = {"true": np.hstack([np.hstack([p[:, i] for p in parts]) for i in (slice(0, 1), slice(1, 1 + k), slice(1 + k, None))])}
    else:
        fits = {lab: C.cross_predict(x, np.hstack([m, a, y]), folds, reader)[1]["kernel"] for lab, x in blocks.items()}
    for lab, p in fits.items():
        ra, ry = (a - p[:, q : q + q * k])[held], (y - p[:, q + q * k :])[held]
        out["bias"][lab], out["unread"][lab] = mean(left(w, ra, ry)), unread(w, m[held], p[held, :q])
    return out


def measures_of(path):
    return [x["name"] for x in json.loads(Path(path).read_text())["measures"]]


def load(a):
    """(representations, ids, this code's labels), checked as quick checks Q and W checked them."""
    import adni_anchors as A

    if a.code[1:] in ("256", "128"):
        import widths304 as W

        reps, ids = W.load(SimpleNamespace(adni=a.adni, width=int(a.code[1:])))
        return reps, ids, B.CODES[a.code[0]]
    codes, _ = S.code_paths(a.adni)
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {}, [], None)
    assert S.export_steps(codes) == {f"Rstop_s{s}": k for s, k in S.STOPS.items()}, "not stage 281's stopping steps"
    if a.code == "image":
        B.with_image(reps, ids, a.image)
    return reps, ids, B.CODES.get(a.code)


def part_cmd(a):
    t0 = time.time()
    reps, ids, labels = load(a)
    names, rows, y, cov, seed = B.table("wmh" if a.set == "ucd" else "whole", ids, a)
    held, fold_read = rows >= len(ids[0]), None
    if a.set == "ucd":  # acquisition is taken out of the measure once, over everyone; Q did it inside each fold, so Q's own read is repeated too
        d = np.column_stack([np.ones(len(y)), cov])
        fold_read = B.read(reps, rows, len(ids[0]), y, cov, seed, a.how, labels)[0]
        y = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    else:
        want = [B.LESION, VENT] if a.set == "two" else measures_of(a.measures)
        i, n = (int(x) for x in a.chunk.split("/"))
        want = want[i::n]
        y, names = y[:, [names.index(x) for x in want]], want
    e = estimate(None if a.code == "true" else {lab: B.block(reps[lab], a.how)[rows] for lab in labels}, y, names, held, seed)
    labs = list(e["bias"])
    np.savez(a.out, set=a.set, how=a.how, code=a.code, names=names, labels=labs, n=len(rows), held=int(held.sum()), k=K, price=e["price"],
             bias=np.array([e["bias"][x] for x in labs]), unread=np.array([e["unread"][x] for x in labs]),
             fold_read=np.zeros(0) if fold_read is None else fold_read)
    print(f"PART {a.set} {a.how} {a.code} {a.chunk}: {len(names)} measures, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5], axis=0)]


def point(x):
    """(1 + resamples,) -> [value, low, high]."""
    return [float(x[0]), *interval(x[1:])]


def word_r1(lo, hi):
    return "clear bias is left" if lo > CLEAR else "little bias is left" if hi < CLEAR else "unclear"


def word_r2(lo, hi):
    return "the rule gives the size" if hi <= SIZE else "it does not" if lo > SIZE else "unclear"


def word_r3(d, lo, hi, pairs):
    if d >= COSTS and lo > 0 and min(pairs) > 0:
        return "the autoencoder costs more"
    if d <= -COSTS and hi < 0 and max(pairs) < 0:
        return "the contrastive code costs more"
    return "no clear difference"


def average_miss(bias, prices, share):
    """R2: |bias - price x unread share| averaged over the measures within each seed, then the seeds' median. (seeds, 1 + resamples, m)."""
    return np.median(np.abs(bias - prices * share).mean(2), 0)


def one_scan(t1, flair):
    """R3: each seed's bias averaged over the two scans: (seeds, 1 + resamples)."""
    return (t1 + flair) / 2


def compare(bias_a, bias_r):
    """Autoencoder minus contrastive: the seeds' medians on every resample, and all nine pairs of seeds."""
    d = np.median(bias_a, 0) - np.median(bias_r, 0)
    return point(d), [float(x - y) for x in bias_a[:, 0] for y in bias_r[:, 0]]


def gather(folder, measures):
    """{(set, how, code): arrays}, the chunks put back in the list's order."""
    out = {}
    for s, h, c in JOBS:
        files = sorted(Path(folder).glob(f"{s}_{h}_{c}_*of*.npz"))
        assert files and len(files) == int(files[0].stem.split("of")[-1]), (s, h, c, "a part is missing")
        got = []
        for f in files:
            with np.load(f, allow_pickle=False) as d:
                got.append({k: d[k] for k in d.files})
        assert all((str(g["set"]), str(g["how"]), str(g["code"]), int(g["k"])) == (s, h, c, K) for g in got)
        assert len({(int(g["n"]), int(g["held"]), tuple(g["labels"])) for g in got}) == 1
        names = [str(x) for g in got for x in g["names"]]
        want = {"best": measures, "two": [B.LESION, VENT], "ucd": [B.UCD]}[s]
        order = [names.index(x) for x in want]
        assert len(names) == len(want)
        out[s, h, c] = {"names": want, "held": int(got[0]["held"]), "n": int(got[0]["n"]), "fold_read": got[0]["fold_read"],
                        "price": np.concatenate([g["price"] for g in got], 1)[:, order],
                        **{k: np.concatenate([g[k] for g in got], 2)[:, :, order] for k in ("bias", "unread")}}
    for s, h, c in JOBS:  # the same studies and people for every code
        first = out[next(j for j in JOBS if j[0] == s)]
        k = [first["names"].index(x) for x in out[s, h, c]["names"]]
        assert np.allclose(out[s, h, c]["price"], first["price"][:, k], atol=1e-9), (s, h, c, "other studies")
    lesion = out["best", "both", "R"]
    k = [lesion["names"].index(x) for x in (B.LESION, VENT)]
    assert np.allclose(out["two", "T1", "R"]["price"], lesion["price"][:, k], atol=1e-9), "one scan met other studies"
    return out


def gates(got, ref281, refq, refw):
    """The largest differences of the reads from what is on file, and the two reference biases."""
    r281, miss = B.reference(ref281), {"both scans, quick check Q": 0.0, "one scan, stage 281": 0.0, "256 and 128 units, quick check W": 0.0}

    def far(key, x, y):
        miss[key] = max(miss[key], float(np.max(np.abs(np.asarray(x) - np.asarray(y)))))

    for c in ("R", "A", "image"):
        g, q = got["best", "both", c], refq["whole"]
        k = [q["names"].index(x) for x in g["names"]]
        file = np.array(q["both"]["image"])[None, k] if c == "image" else np.array(q["both"][f"{c}_seeds"])[:, k]
        far("both scans, quick check Q", 1 - g["unread"][:, 0], file)
        u, q = got["ucd", "both", c], refq["wmh"]
        far("both scans, quick check Q", u["fold_read"][:, 0], [q["both"]["image"][0]] if c == "image" else np.array(q["both"][f"{c}_seeds"])[:, 0])
        if c != "image":
            one = np.median((1 - got["two", "T1", c]["unread"][:, 0] + 1 - got["two", "FLAIR", c]["unread"][:, 0]) / 2, 0)
            far("one scan, stage 281", one, [r281["whole"][x][c] for x in (B.LESION, VENT)])
    for w in ("256", "128"):
        for c in ("R", "A"):
            q = refw(w)
            far("256 and 128 units, quick check W", np.median(1 - got["two", "both", c + w]["unread"][:, 0], 0),
                [q["both"][c][q["names"].index(x)] for x in (B.LESION, VENT)])
    t = got["best", "both", "true"]
    j = t["names"].index(B.LESION)
    return {"reads": miss, "true": [float(t["bias"][0, 0, j]), float(t["bias"][0, 0].mean())], "nothing": [float(t["price"][0, j]), float(t["price"][0].mean())]}


def side(g, j):
    """One code on one measure: bias, unread share, what the rule says and bias minus it, all the seeds' medians."""
    b, u, p = g["bias"][:, :, j], g["unread"][:, :, j], g["price"][:, j]
    return {"bias": point(np.median(b, 0)), "unread": point(np.median(u, 0)), "price": point(p), "rule": point(np.median(p * u, 0)),
            "over": point(np.median(b - p * u, 0)), "seeds": b[:, 0].tolist()}


def join(a):
    got = gather(a.parts, measures_of(a.measures))
    w = json.loads(Path(a.refw).read_text())
    refw = lambda width: w[width]["whole"]
    out = {"gate": gates(got, a.ref281, json.loads(Path(a.refq).read_text()), refw), "codes": {}, "each": {}, "r2": {}, "between": {}}
    for s, h, c in JOBS:
        g = got[s, h, c]
        out["codes"][f"{s} {h} {c}"] = {"held": g["held"], "n": g["n"], **{x: side(g, j) for j, x in enumerate(g["names"]) if s != "best" or x in (B.LESION, VENT)}}
    for c in ("R", "A", "image"):
        g = got["best", "both", c]
        m = average_miss(g["bias"], g["price"], g["unread"])
        signed = np.median((g["bias"] - g["price"] * g["unread"]).mean(2), 0)
        out["r2"][c] = {"miss": point(m), "signed": point(signed)}
        out["each"][c] = {"names": g["names"], "bias": np.median(g["bias"][:, 0], 0).tolist(), "unread": np.median(g["unread"][:, 0], 0).tolist(), "price": g["price"][0].tolist()}
    for x in (B.LESION, VENT):
        j, k = got["best", "both", "R"]["names"].index(x), [B.LESION, VENT].index(x)
        one = {c: one_scan(got["two", "T1", c]["bias"][:, :, k], got["two", "FLAIR", c]["bias"][:, :, k]) for c in ("R", "A", "image")}
        d, pairs = compare(one["A"], one["R"])
        out["between"][f"one {x}"] = {"delta": d, "pairs": pairs, **{c: point(np.median(v, 0)) for c, v in one.items()}}
        d, pairs = compare(got["best", "both", "A"]["bias"][:, :, j], got["best", "both", "R"]["bias"][:, :, j])
        out["between"][f"both {x}"] = {"delta": d, "pairs": pairs}
    d, pairs = compare(got["ucd", "both", "A"]["bias"][:, :, 0], got["ucd", "both", "R"]["bias"][:, :, 0])
    out["between"][f"both {B.UCD}"] = {"delta": d, "pairs": pairs}
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", {k: round(v, 6) for k, v in out["gate"]["reads"].items()}, flush=True)


def passed(g):
    return max(g["reads"].values()) <= B.TOL and max(abs(x) for x in g["true"]) <= 0.03 and min(g["nothing"]) >= 0.3


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    g, ok = d["gate"], passed(d["gate"])
    f = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
    s = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    lines = [f"Gate 2, largest difference from the reads on file: " + "; ".join(f"{k} {v:.6f}" for k, v in g["reads"].items()),
             f"Gate 3 (lesion load, mean of the measures): true measure adjusted {g['true'][0]:+.3f}, {g['true'][1]:+.3f}; nothing adjusted {g['nothing'][0]:.3f}, {g['nothing'][1]:.3f}",
             "GATES PASS" if ok else "A GATE FAILS, nothing is read"]
    if ok:
        for c in ("R", "A"):
            x = d["codes"][f"best both {c}"][B.LESION]
            lines.append(f"RULE R1, lesion load, both scans, {NAMES[c]}: bias left {f(x['bias'])}: {word_r1(*x['bias'][1:]).upper()}")
        for c in ("R", "A"):
            m = d["r2"][c]["miss"]
            lines.append(f"RULE R2, {len(d['each'][c]['names'])} measures, both scans, {NAMES[c]}: average miss {f(m)}: {word_r2(*m[1:]).upper()}")
        b = d["between"][f"one {B.LESION}"]
        lines.append(f"RULE R3, lesion load, one scan: autoencoder {f(b['A'])}, contrastive {f(b['R'])}, difference {s(b['delta'])}, "
                     f"seed pairs {min(b['pairs']):+.3f} to {max(b['pairs']):+.3f}: {word_r3(*b['delta'], b['pairs']).upper()}")
        for x, title in ((B.LESION, "Lesion load"), (VENT, "Right lateral ventricle")):
            lines.append(f"\nAlways reported, {title}, both scans (bias left; the rule says; bias minus the rule; unread share)")
            for c in ("R", "A", "image"):
                v = d["codes"][f"best both {c}"][x]
                lines.append(f"  {NAMES[c]:24s} {f(v['bias'])}; {v['rule'][0]:.3f}; {s(v['over'])}; {v['unread'][0]:.3f}; seeds " + ", ".join(f"{q:.3f}" for q in v["seeds"]))
            v = d["codes"]["best both true"][x]
            lines.append(f"  true measure {v['bias'][0]:+.3f}; nothing adjusted {f(v['price'])}")
            q = d["between"][f"both {x}"]
            lines.append(f"  autoencoder minus contrastive {s(q['delta'])}, seed pairs {min(q['pairs']):+.3f} to {max(q['pairs']):+.3f}")
            q = d["between"][f"one {x}"]
            lines.append(f"  one scan: autoencoder {f(q['A'])}, contrastive {f(q['R'])}, image {f(q['image'])}, difference {s(q['delta'])}")
            for h in C.VIEWS:
                lines.append(f"    {h:5s} " + "; ".join(f"{NAMES[c]} {d['codes'][f'two {h} {c}'][x]['bias'][0]:.3f} (rule {d['codes'][f'two {h} {c}'][x]['rule'][0]:.3f})" for c in ("R", "A", "image")))
            for wd in ("256", "128"):
                lines.append("    " + "; ".join(f"{NAMES[c + wd]} {f(d['codes'][f'two both {c + wd}'][x]['bias'])} (rule {d['codes'][f'two both {c + wd}'][x]['rule'][0]:.3f})" for c in ("R", "A")))
        lines.append("\nDescribed, UC Davis lesion volume, both scans (bias left; the rule says; unread share)")
        for c in ("R", "A", "image"):
            v = d["codes"][f"ucd both {c}"][B.UCD]
            lines.append(f"  {NAMES[c]:24s} {f(v['bias'])}; {v['rule'][0]:.3f}; {v['unread'][0]:.3f}; {word_r1(*v['bias'][1:])}")
        lines.append(f"  autoencoder minus contrastive {s(d['between'][f'both {B.UCD}']['delta'])}")
        lines.append("\nDescribed, the 84 measures: average miss, signed")
        lines += [f"  {NAMES[c]:24s} {f(d['r2'][c]['miss'])}; {s(d['r2'][c]['signed'])}" for c in ("R", "A", "image")]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--set", choices=("best", "two", "ucd"), required=True)
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=sorted({c for _, _, c in JOBS}), required=True)
    r.add_argument("--measures", required=True)
    r.add_argument("--chunk", default="0/1")
    r.add_argument("--image")
    for flag in B.FLAGS:
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--measures", "--ref281", "--refq", "--refw"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    {"part": part_cmd, "join": join, "rule": lambda a: rule(a.result, a.out)}[a.cmd](a)


if __name__ == "__main__":
    main()
