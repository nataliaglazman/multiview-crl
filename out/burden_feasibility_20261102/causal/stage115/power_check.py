"""Check S14 (rules in HANDOFF section 5, written 3 Dec about 15:30, before this code ran): why stage 115b's kernel and
linear block tests disagree on NfL. Synthetic and ADNI-shaped; block_graph's tests and PC are imported unchanged.

456 rows (115b's subsample size): the nine tabular nodes on stage 115's tabular graph, and a 14-unit image block, a
random orthogonal mix of six latents (age, sex, MMSE's image parent, a disease latent, two free ones) plus noise, all
as normal scores. Scenarios (20 draws each): P0-P3, linear age effects and image -> NfL through the disease latent at
gamma 0, .1, .2, .3; S1, S2, no image-NfL link but NfL = exp(kappa age) and the image's age latent = age +
kappa (age^2 - 1), kappa .5 and 1.0; PS, gamma .2 with kappa 1.0. f is the share of draws whose PC graph (alpha .01,
background knowledge on, as 115b) has the image adjacent to NfL, per test.

    python power_check.py run OUT.json [--draws 20] [--jobs 12]
    python power_check.py read OUT.json [--summary TXT]
"""

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

import block_graph as B

N, K = 456, 14
SCENARIOS = {"P0": (0.0, 0.0), "P1": (0.1, 0.0), "P2": (0.2, 0.0), "P3": (0.3, 0.0), "S1": (0.0, 0.5),
             "S2": (0.0, 1.0), "PS": (0.2, 1.0)}
DRAWS = 20
TAB = B.G.TABULAR


def z(x):
    return (x - x.mean()) / x.std()


def generate(gamma, kappa, seed, n=N, k=K):
    rng = np.random.default_rng([1414, seed])
    e = lambda: rng.normal(size=n)  # noqa: E731
    age, edu = e(), e()
    male = (rng.random(n) < 0.5).astype(float)
    apoe4 = rng.binomial(2, 0.2, size=n).astype(float)
    age_lat = z(age + kappa * (age ** 2 - 1))
    sex_lat = z(z(male) + 0.3 * e())
    disease, mmse_lat, free1, free2 = e(), e(), e(), e()
    nfl = 0.4 * (z(np.exp(kappa * age)) if kappa > 0 else age) + gamma * disease + e()
    ptau = 0.4 * z(apoe4) + 0.3 * z(nfl) + e()
    ab = -0.4 * z(apoe4) - 0.3 * z(ptau) + e()
    gfap = 0.3 * age + 0.3 * z(ptau) + 0.3 * z(nfl) + e()
    mmse = 0.3 * edu - 0.3 * z(ptau) - 0.2 * z(gfap) + 0.3 * mmse_lat + e()
    latents = np.column_stack([age_lat, sex_lat, disease, mmse_lat, free1, free2])
    mix = np.linalg.qr(rng.normal(size=(k, latents.shape[1])))[0].T  # orthonormal rows
    block = latents @ mix + 0.3 * rng.normal(size=(n, k))
    tab = np.column_stack([age, male, edu, apoe4, ptau, ab, nfl, gfap, mmse])
    return B.G.normal_scores(np.column_stack([tab, block]))


def job(task):
    name, draw, kind = task
    gamma, kappa = SCENARIOS[name]
    g, _ = B.discover(generate(gamma, kappa, draw), 0.01, "knowledge", kind)
    img = B.IMAGE
    return task, {n: bool(g[TAB.index(n), img] != 0) for n in ("nfl", "age", "mmse", "gfap")}


def run(out, draws=DRAWS, jobs=12):
    tasks = [(s, d, kind) for kind in B.TESTS for s in SCENARIOS for d in range(draws)]
    found = {}
    with mp.get_context("fork").Pool(jobs) as pool:
        for (s, d, kind), adj in pool.imap_unordered(job, tasks):
            found.setdefault(f"{s}/{kind}", []).append(adj)
    report = {"scenarios": {s: {"gamma": g, "kappa": k} for s, (g, k) in SCENARIOS.items()}, "draws": draws,
              "f": {key: {n: float(np.mean([a[n] for a in v])) for n in ("nfl", "age", "mmse", "gfap")}
                    for key, v in found.items()}}
    report["rules"] = rules(report)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def rules(r):
    f = r["f"]
    power = [s for s in ("P1", "P2", "P3") if f[f"{s}/linear"]["nfl"] >= 0.5 and f[f"{s}/kernel"]["nfl"] <= 0.1]
    spurious = f["S2/linear"]["nfl"] >= 0.3 and f["S2/kernel"]["nfl"] <= 0.1
    verdict = ("both" if power and spurious else "power only" if power else "spurious only" if spurious else
               "neither")
    return {"P": power, "S": spurious, "verdict": verdict}


def read(path, summary=None):
    r = json.loads(Path(path).read_text())
    lines = [f"== Check S14: kernel against linear block tests on ADNI-shaped data ({r['draws']} draws per scenario, "
             f"{N} rows, a {K}-unit block, PC at alpha .01 with background knowledge)",
             "   f = share of draws with the image adjacent to: NfL (the question) | age, MMSE (sanity) | GFAP",
             f"   {'scenario':10s} {'gamma':>5s} {'kappa':>5s} | {'linear NfL':>10s} {'kernel NfL':>10s} | "
             f"{'lin age':>7s} {'ker age':>7s} {'lin MMSE':>8s} {'ker MMSE':>8s} | {'lin GFAP':>8s} {'ker GFAP':>8s}"]
    for s, p in r["scenarios"].items():
        li, ke = r["f"][f"{s}/linear"], r["f"][f"{s}/kernel"]
        lines.append(f"   {s:10s} {p['gamma']:5.1f} {p['kappa']:5.1f} | {li['nfl']:10.2f} {ke['nfl']:10.2f} | "
                     f"{li['age']:7.2f} {ke['age']:7.2f} {li['mmse']:8.2f} {ke['mmse']:8.2f} | {li['gfap']:8.2f} "
                     f"{ke['gfap']:8.2f}")
    ru = r["rules"]
    lines.append(f"\n(P) power: {'holds at ' + ', '.join(ru['P']) if ru['P'] else 'does not hold'} (some gamma with "
                 f"linear f >= .5 and kernel f <= .1)")
    lines.append(f"(S) spurious: {'holds' if ru['S'] else 'does not hold'} (S2: linear f >= .3 and kernel f <= .1)")
    lines.append(f"verdict: {ru['verdict']}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return ru["verdict"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--draws", type=int, default=DRAWS)
    r.add_argument("--jobs", type=int, default=12)
    s = sub.add_parser("read")
    s.add_argument("report", type=Path)
    s.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.draws, a.jobs)
        read(a.out)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    sys.exit(main())
