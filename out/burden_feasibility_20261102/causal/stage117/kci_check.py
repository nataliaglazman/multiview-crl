"""Check S15 (rules in HANDOFF section 5, written 3 Dec about 23:55, before this code ran): is the kernel test
calibrated as stages 115b, 117 and 117b run it (block_graph.kernel_p: causal-learn's KCI with median-heuristic widths
and its gamma approximation of the null, on normal scores)? Synthetic only.

Null draws, 300 per condition at 570, 456 and 163 rows: marginal, a 14-column X (four latents mixed, plus noise)
against an independent column; conditional, X's columns non-linear in age and dependent on sex, Y = exp(age) + noise,
given Z = (the spline of age, sex) as in stage 117. Agreement at 456 rows: the gamma p-value against KCI's own
statistic with 1,000 permutations (marginal), and against causal-learn's spectral null (conditional, approx=False).
Power (described): Y = exp(age) + gamma * (an X latent free of age and sex) + noise, kernel beside the safe linear test.

    python kci_check.py run OUT.json [--draws 300] [--jobs 8]
    python kci_check.py read OUT.json [--summary TXT]
"""

import argparse
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import age_check as S

B, G = S.B, S.G
K, ROWS, DRAWS = 14, (570, 456, 163), 300
AGREE_DRAWS, SPECTRAL_DRAWS, PERMS, POWER_DRAWS = 100, 60, 1000, 100
MARGINAL_GAMMA, GAMMAS = 0.15, (0.15, 0.3)
LIBERAL = {0.01: 0.025, 0.05: 0.08}


def marginal(n, seed, gamma=0.0):
    rng = np.random.default_rng([1515, 0, n, seed])
    lat = rng.normal(size=(n, 4))
    x = lat @ rng.normal(size=(4, K)) + 0.5 * rng.normal(size=(n, K))
    y = gamma * lat[:, :1] + rng.normal(size=(n, 1))
    z = G.normal_scores(np.column_stack([x, y]))
    return z[:, :K], z[:, K:]


def conditional(n, seed, gamma=0.0):
    rng = np.random.default_rng([1515, 1, n, seed])
    age, sex = rng.normal(size=n), (rng.random(n) < 0.5).astype(float)
    lat = np.column_stack([age ** 2, np.exp(age), np.sin(2 * age), age, sex, rng.normal(size=n)])
    lat = (lat - lat.mean(0)) / lat.std(0)
    x = lat @ rng.normal(size=(lat.shape[1], K)) + 0.5 * rng.normal(size=(n, K))
    e = np.exp(age)
    y = (e - e.mean()) / e.std() + gamma * lat[:, -1] + rng.normal(size=n)  # lat[:, -1]: in X, free of age and sex
    z = G.normal_scores(np.column_stack([age, sex, x, y]))
    return z[:, 2: 2 + K], z[:, 2 + K:], np.column_stack([S.rcs(z[:, 0]), z[:, 1]])


def permutation_p(x, y, perms=PERMS, seed=0):
    from causallearn.utils.KCI.KCI import KCI_UInd

    t = KCI_UInd(est_width="median")
    stat, kxc, kyc = t.HSIC_V_statistic(*t.kernel_matrix(x, y))
    rng = np.random.default_rng([1515, 2, seed])
    hits = 0
    for _ in range(perms):
        p = rng.permutation(len(x))
        hits += np.sum(kxc * kyc[np.ix_(p, p)]) >= stat
    return (1 + hits) / (1 + perms)


def spectral_p(x, y, z):
    from causallearn.utils.KCI.KCI import KCI_CInd

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(KCI_CInd(est_width="median", approx=False).compute_pvalue(x, y, z)[0])


def job(task):
    part, n, seed, gamma = task
    if part == "marginal":
        x, y = marginal(n, seed, gamma)
        return task, {"kernel": B.kernel_p(x, y, None)}
    if part == "permutation":
        x, y = marginal(n, seed, gamma)
        return task, {"kernel": B.kernel_p(x, y, None), "permutation": permutation_p(x, y, seed=seed)}
    x, y, z = conditional(n, seed, gamma)
    out = {"kernel": B.kernel_p(x, y, z)}
    if part == "spectral":
        out["spectral"] = spectral_p(x, y, z)
    if part == "power":
        out["linear"] = S.linear_p(x, y, z)
    return task, out


def tasks(draws=DRAWS):
    out = [(part, n, s, 0.0) for part in ("marginal", "conditional") for n in ROWS for s in range(draws)]
    out += [("permutation", 456, s, g) for g in (0.0, MARGINAL_GAMMA) for s in range(AGREE_DRAWS)]
    out += [("spectral", 456, s, g) for g in (0.0, 0.3) for s in range(SPECTRAL_DRAWS)]
    out += [("power", 456, s, g) for g in GAMMAS for s in range(POWER_DRAWS)]
    return sorted(out, key=lambda t: t[0] not in ("spectral", "permutation"))  # the slow ones first


def run(out, draws=DRAWS, jobs=8):
    results = {}
    with mp.get_context("fork").Pool(jobs) as pool:
        for i, (task, p) in enumerate(pool.imap_unordered(job, tasks(draws))):
            results["/".join(map(str, task))] = p
            if (i + 1) % 500 == 0:
                print(f"{i + 1} tests", flush=True)
    report = {"settings": {"rows": ROWS, "draws": draws, "columns": K, "perms": PERMS, "liberal": LIBERAL,
                           "marginal gamma": MARGINAL_GAMMA, "gammas": GAMMAS},
              "p": results}
    report["rules"] = rules(report)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def series(r, part, n, gamma, key):
    return np.array([v[key] for k, v in r["p"].items() if k.startswith(f"{part}/{n}/") and k.endswith(f"/{gamma}")])


def rules(r):
    rates, liberal = {}, []
    for part in ("marginal", "conditional"):
        for n in ROWS:
            p = series(r, part, n, 0.0, "kernel")
            rates[f"{part}/{n}"] = {str(a): round(float(np.mean(p < a)), 4) for a in LIBERAL}
            liberal += [f"{part}/{n} at {a}" for a, cap in LIBERAL.items() if np.mean(p < a) > cap]
    agree = {}
    for part, other, alt in (("permutation", "permutation", MARGINAL_GAMMA), ("spectral", "spectral", 0.3)):
        a = np.concatenate([series(r, part, 456, g, "kernel") for g in (0.0, alt)])
        b = np.concatenate([series(r, part, 456, g, other) for g in (0.0, alt)])
        same = float(np.mean((a < 0.01) == (b < 0.01)))
        rho = float(spearmanr(a, b)[0])
        agree[part] = {"same decision": round(same, 4), "spearman": round(rho, 4), "holds": same >= 0.95 and rho >= 0.9}
    power = {str(g): {k: round(float(np.mean(series(r, "power", 456, g, k) < 0.01)), 4) for k in ("kernel", "linear")}
             for g in GAMMAS}
    return {"rates": rates, "liberal": liberal, "verdict": "calibrated" if not liberal else "liberal",
            "agreement": agree, "power": power}


def read(path, summary=None):
    r = json.loads(Path(path).read_text())
    ru = r["rules"]
    lines = [f"== Check S15: the kernel test as stages 115b, 117 and 117b run it (KCI, median widths, gamma null), "
             f"{r['settings']['draws']} null draws per condition",
             "   rejection rate under the null at alpha .01 | .05 (rule: at most .025 | .08)"]
    for key, v in ru["rates"].items():
        lines.append(f"   {key:18s} {v['0.01']:.3f} | {v['0.05']:.3f}")
    for part, v in ru["agreement"].items():
        lines.append(f"   agreement, gamma p-value against the {part} null (456 rows): same decision at .01 in "
                     f"{v['same decision']:.2f} of draws, Spearman {v['spearman']:.2f} -> "
                     f"{'holds' if v['holds'] else 'fails'}")
    lines.append("   power given age (spline) and sex, 456 rows, share with p < .01: " + "; ".join(
        f"gamma {g}: kernel {v['kernel']:.2f}, linear {v['linear']:.2f}" for g, v in ru["power"].items()))
    lines.append(f"\nverdict: {ru['verdict']}" + (f" ({', '.join(ru['liberal'])})" if ru["liberal"] else ""))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return ru


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--draws", type=int, default=DRAWS)
    r.add_argument("--jobs", type=int, default=8)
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
