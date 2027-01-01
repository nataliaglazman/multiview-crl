"""Made-up people for test 1, in the files that region_adds.py reads. Nothing here comes from a real person.

    python made_up.py make DATA [--extra .05] [--where one|six] [--region g04] [--kind plain] [--people 780] [--seed 0]
    python made_up.py trial OUT.txt [--studies 200] [--jobs 2]        the table on the rules page, with the real script

A made-up brain has 20 features that FreeSurfer measures and 160 that it does not (10 per region). The score follows
age, education, the FreeSurfer table (partly curved), site, and, if --extra is above 0, features that only codes hold.
An extra of .05 means that the codes hold 5% of the differences in the measured scores, on top of the known measures.

Kinds of study: plain; skewed (ill people vary more, lopsided scores); curved (half of the table's effect is curved);
copy (one region copies the three measures that matter most, and none of them is on the short list); site (scores and
codes both differ a lot between sites); second (FreeSurfer measures the truth with 10% error, the codes read the truth).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import region_adds as T

KNOWN, OWN, TABLE = 20, 10, 254
HELD = 0.863  # of a hidden feature's share of the true score, this much is both in the codes (.904) and in the ten tests (.954)
KINDS = ("plain", "skewed", "curved", "copy", "site", "second")
TESTS = 10
MARKERS = {"amyloid": 0.81, "ab42_40": 0.74, "ptau217": 0.74, "tau": 0.54, "nfl": 0.54, "gfap": 0.54}  # who has each (stage 322)
z = T.zscore


def names():
    short = [c for part in T.SHORT.values() for c in part]
    return short + [f"ST{300 + j}{'TA' if j % 2 else 'SV'}" for j in range(TABLE - len(short) - 1)] + ["ST10CV"]


def one_hot(k, n_kinds):
    return np.eye(n_kinds)[k]


def people(rng, n, kind="plain"):
    """Everything about the made-up people except their scores and codes."""
    ageing = rng.standard_normal(n)
    pull = rng.uniform(0, 0.6, KNOWN)
    a = ageing[:, None] * pull + rng.standard_normal((n, KNOWN)) * np.sqrt(1 - pull**2)
    age = 73 + 7 * (0.6 * ageing + 0.8 * rng.standard_normal(n))
    cov = np.column_stack([age, rng.integers(0, 2, n), rng.binomial(2, 0.25, n), np.clip(rng.normal(16, 2.7, n).round(), 6, 20)])
    main = np.concatenate([np.arange(14) % KNOWN, rng.integers(0, KNOWN, TABLE - 14)])
    share = np.concatenate([np.full(14, 0.8), rng.uniform(0.3, 0.8, TABLE - 14)])
    truth = z(a[:, main] * np.sqrt(share * 0.85) + a[:, rng.integers(0, KNOWN, TABLE)] * np.sqrt(share * 0.15)
              + rng.standard_normal((n, TABLE)) * np.sqrt(1 - share))
    table = z(np.sqrt(0.9) * truth + np.sqrt(0.1) * rng.standard_normal(truth.shape)) if kind == "second" else truth
    site = rng.integers(0, 40, n)
    quality = 0.3 * ageing[:, None] + rng.standard_normal((n, 17))
    return {"cov": cov, "table": table, "truth": truth, "lesion": z(0.5 * ageing + rng.standard_normal(n)), "site": site,
            "acq": np.column_stack([one_hot(site, 40), one_hot(site % 6, 6), one_hot(site % 3, 3), one_hot(site % 2, 2)]),
            "quality": quality, "trained": rng.random(n) < 0.72, "a": a, "own": rng.standard_normal((n, T.REGIONS, OWN)),
            "table_names": np.array(names())}


def key(kind):
    """The three measures that matter most: on the short list, or elsewhere in the table for the kind "copy"."""
    return slice(100, 103) if kind in ("copy", "second") else slice(0, 3)


def region_codes(rng, w, kind="plain", runs=T.RUNS, units=32):
    """16 networks x runs, for T1 and FLAIR: five known features, the region's own ten, and what one scan alone shows."""
    n, own_weight = len(w["cov"]), np.linspace(1, 0.3, OWN)
    out = np.empty((2, runs, T.REGIONS, n, units), np.float32)
    pull = 0.6 if kind == "site" else 0.08
    for g in range(T.REGIONS):
        shown = np.concatenate([w["a"][:, rng.choice(KNOWN, 5, replace=False)], w["own"][:, g] * own_weight], 1)
        if kind in ("copy", "second") and g == 0:
            shown = np.concatenate([w["truth"][:, key(kind)] * 1.5, shown], 1)
        alone = rng.standard_normal((2, n, 24)) * 1.1
        for r in range(runs):
            for v in range(2):
                x = np.concatenate([shown, alone[v]], 1)
                mix = rng.standard_normal((x.shape[1], units)) / np.sqrt(shown.shape[1])
                place = rng.standard_normal((40, units))[w["site"]]
                blur = w["quality"][:, :3] @ rng.standard_normal((3, units))
                out[v, r, g] = np.tanh(0.8 * x @ mix + pull * place + 0.08 * blur) + 0.15 * rng.standard_normal((n, units))
    return out


def whole_codes(rng, w, holds, alone=1.1, runs=T.RUNS, units=512):
    """Whole-brain codes: all known features, and every hidden feature at the strength `holds`."""
    n = len(w["cov"])
    own = w["own"].reshape(n, -1) * np.tile(np.linspace(1, 0.3, OWN), T.REGIONS) * holds
    shown, single = np.concatenate([w["a"] * 2, own], 1), rng.standard_normal((2, n, 60)) * alone
    out = np.empty((2, runs, 1, n, units), np.float32)
    for r in range(runs):
        for v in range(2):
            x = np.concatenate([shown, single[v]], 1)
            out[v, r, 0] = np.tanh(0.8 * x @ rng.standard_normal((x.shape[1], units)) / np.sqrt(shown.shape[1])) \
                + 0.15 * rng.standard_normal((n, units))
    return out


def cognition(rng, w, extra=0.0, where="one", kind="plain", region=None):
    """The true score behind the ten tests, and the regions that hold its extra."""
    t, k = w["truth"], w["truth"][:, key(kind)]
    sparse = z(k @ np.array([0.8, 0.5, 0.4]))
    dense = z(t @ rng.standard_normal(t.shape[1]))
    bend = z(np.maximum(k[:, 0], 0) ** 2 - 0.5 * t[:, 3] * t[:, 4])
    curved = 0.5 if kind == "curved" else 0.2
    known = z(np.sqrt(0.5 - curved / 2 + 0.1) * sparse + np.sqrt(0.5 - curved / 2 - 0.1) * dense + np.sqrt(curved) * bend)
    cov = z(w["cov"])
    person, place = z(-0.8 * cov[:, 0] + 0.6 * cov[:, 3]), z(rng.standard_normal(40)[w["site"]])
    at = [int(rng.integers(T.REGIONS)) if region is None else region] if where == "one" else sorted(
        int(g) for g in rng.choice(T.REGIONS, 6, replace=False))
    hidden = z(w["own"][:, at, 4].sum(1))
    site = 0.10 if kind == "site" else 0.02
    noise = rng.standard_normal(len(t))
    if kind == "skewed":
        noise = z(noise * np.exp(0.45 * known))
    y = np.sqrt(0.12) * person + np.sqrt(0.30) * known + np.sqrt(site) * place + np.sqrt(extra) * hidden \
        + np.sqrt(1 - 0.42 - site - extra) * noise
    return z(np.exp(0.35 * z(y))) if kind == "skewed" else z(y), (at if extra > 0 else [])


def composite(tests):
    """The main pattern of the ten test scores, as stage 232 makes it. Its sign follows the first test, the MMSE."""
    x = z(tests)
    _, v = np.linalg.eigh(np.corrcoef(x.T))
    w = v[:, -1] * (1 if v[0, -1] >= 0 else -1)
    return z(x @ w)


def ten_tests(rng, y, missing=0.0):
    """Ten noisy tests of one score. Some go down as the score goes up, and two pile up at zero, as real ones do."""
    x = np.sqrt(0.7) * y[:, None] + np.sqrt(0.3) * rng.standard_normal((len(y), TESTS))
    x *= np.array([1, -1, -1, -1, 1, 1, 1, 1, 1, -1])
    x[:, 2:4] = np.maximum(np.exp(x[:, 2:4]) - 0.6, 0)
    if missing:
        x[rng.random(len(y)) < missing] = np.nan
    return x


def order_of(n, seed):
    return hashlib.sha256(f"made-up people {n} {seed}".encode()).hexdigest()


def make(data, extra, where, kind, n, seed, region=None, missing=0.11):
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 7])
    w = people(rng, n, kind)
    order = np.array(order_of(n, seed))
    y, at = cognition(rng, w, extra / HELD, where, kind, region)
    codes = {"regions": region_codes(rng, w, kind), "contrastive": whole_codes(rng, w, 0.5),
             "autoencoder": whole_codes(rng, w, 0.2, 1.4), "patterns": region_codes(rng, w, kind, runs=1)}
    tests = ten_tests(rng, y, missing)
    scored, score = np.isfinite(tests).all(1), np.full(n, np.nan)
    score[scored] = composite(tests[scored])
    np.savez(data / "people.npz", order=order, rows=np.arange(n), scored=scored, **{
        k: w[k] for k in ("cov", "table", "table_names", "lesion", "acq", "quality", "trained")})
    for k, c in codes.items():
        np.savez(data / f"code_{k}.npz", t1=c[0], flair=c[1], order=order)
    markers = np.column_stack([cognition(rng, w, 0.0, "one", kind)[0] for _ in MARKERS])
    for j, have in enumerate(MARKERS.values()):
        markers[rng.random(n) > have, j] = np.nan
    np.savez(data / "scores.npz", order=order, cognition=score, markers=markers, marker_names=np.array(list(MARKERS)),
             extra_amyloid=one_hot(rng.integers(0, 3, n), 3)[:, 1:])
    (data / "counts.json").write_text(json.dumps({"made up": True, "people": n, "extra": extra, "where": where, "kind": kind,
                                                   "regions that hold the extra": [f"g{g:02d}" for g in at]}, indent=1) + "\n")
    print(f"{n} made-up people in {data}, {int(scored.sum())} with a score. Extra: {extra:.0%}"
          + (f", held by {', '.join(T.region(g) for g in at)}" if at else ""))


# --------------------------------------------------------------------------------------------- the table on the rules page


def one_study(kind, extra, where, n, i):
    """A new made-up study: the corrected chance, whether a region that holds the extra is found, and the share."""
    rng = np.random.default_rng([11, KINDS.index(kind), int(extra * 1000), int(where == "six"), i])
    w = people(rng, n, kind)
    c = region_codes(rng, w, kind)
    y, at = cognition(rng, w, extra / HELD, where, kind)
    y = T.bell(composite(ten_tests(rng, y)))
    r = T.question(w, np.arange(n), y, {"t1": c[0], "flair": c[1]}, rng, T.DRAWS_CHECK)
    named = [g for g, v in enumerate(r["region_corrected"]) if v <= T.BAR]
    return r["p"], len(set(named) & set(at)), len(set(named) - set(at)), r["total_share"], r["total_share_sd"]


ROWS = [("plain", 0, "one"), ("skewed", 0, "one"), ("curved", 0, "one"), ("copy", 0, "one"), ("site", 0, "one"),
        ("second", 0, "one"), ("plain", 0.02, "one"), ("plain", 0.03, "one"), ("plain", 0.05, "one"),
        ("plain", 0.05, "six")]


def trial(out, studies, jobs, n, rows=None):
    t0, lines = time.time(), []
    for kind, extra, where in rows or ROWS:
        r = np.array(T.side_by_side_jobs(jobs, one_study, [(kind, extra, where, n, i) for i in range(studies)]))
        lines.append(f"{kind:7s} extra {extra:4.0%} in {where:3s}: yes in {np.mean(r[:, 0] <= T.BAR):6.1%} of {studies}; "
                     f"right region named {np.mean(r[:, 1] > 0):5.1%}, a wrong one {np.mean(r[:, 2] > 0):5.1%}; "
                     f"share read as {r[:, 3].mean():.1%} (spread {r[:, 3].std():.1%}, given {r[:, 4].mean():.1%})")
        print(lines[-1], f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
        Path(out).write_text(f"{n} made-up people per study, {T.DRAWS_CHECK} chance draws\n" + "\n".join(lines) + "\n")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("data"), m.add_argument("--extra", type=float, default=0.0)
    m.add_argument("--where", choices=("one", "six"), default="one"), m.add_argument("--kind", choices=KINDS, default="plain")
    m.add_argument("--region", choices=[f"g{g:02d}" for g in range(T.REGIONS)], help="the region that holds the extra")
    m.add_argument("--people", type=int, default=780), m.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("trial")
    t.add_argument("out"), t.add_argument("--studies", type=int, default=200), t.add_argument("--jobs", type=int, default=2)
    t.add_argument("--people", type=int, default=650), t.add_argument("--only", nargs="*", type=int, help="rows of the table")
    o = a.parse_args(argv)
    if o.command == "make":
        make(o.data, o.extra, o.where, o.kind, o.people, o.seed, None if o.region is None else int(o.region[1:]))
    else:
        trial(o.out, o.studies, o.jobs, o.people, None if o.only is None else [ROWS[j] for j in o.only])


if __name__ == "__main__":
    sys.exit(main())
