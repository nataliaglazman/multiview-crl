"""Stage 278, part A (rules in causal/stage278/NOTES.md, written before any result). No training.

Which own part each existing code lost: stage 96's kernel readout again (same folds, same grid), with the
predictions kept, so every code gives per view the R2 of each own part, the own-parts spectrum and the lost
direction's share on each part.

    python causal/stage278/tally.py run   [--workers 6]     # writes tally.json; gate G1 against the stored values
    python causal/stage278/tally.py read                    # writes tally.txt from tally.json; reads rule T1
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path.insert(0, str(D))
sys.path.insert(0, str(D / "causal" / "stage96"))

VIEWS = (("T1", "emb_view1"), ("FLAIR", "emb_view2"))
PAIR = [1, 2]  # ventricle and burden, in content_factor_names' order
HOLD = 0.40
MAINLY, NAMED = 0.50, 0.25
PRIMARY = ("main8recipe", "main8aninfonce", "main8euc", "n20k")
REFERENCE = {  # whose complete codes each group's deficits are read against (None: shares only)
    "main8recipe": ("main8recipe",), "main8aninfonce": ("main8recipe",), "main8euc": ("main8recipe",),
    "main8plain": ("main8recipe",), "main8plaineuc": ("main8recipe",), "n20k": ("main8recipe",),
    "main10": ("main10",), "mainuni10": ("main10",),
    "quarter8": ("quarter10", "quarter11"), "quarter10": ("quarter10", "quarter11"),
    "quarter11": ("quarter10", "quarter11"),
    "drawn12": None, "drawn13": None, "drawn14": None, "drawn16": None,
}


def codes():
    """label -> (group, bundle path, stored row), from stage 116's groups and stage 250's 20,000-subject arm."""
    out = {}
    for path in sorted((D / "causal" / "stage116").glob("*.json")):
        for label, row in json.loads(path.read_text()).items():
            out[label] = (path.stem, row["path"], row)
    for label, row in json.loads((D / "causal" / "stage250" / "a.json").read_text()).items():
        if label.startswith("n20k_"):
            out[label] = ("n20k", row["path"], row)
    return out


def directions(own, predicted):
    """The own-parts spectrum (R2 per direction, best first) and each direction's squared weights on the own parts."""
    whiten = np.linalg.inv(np.linalg.cholesky(np.atleast_2d(np.cov(own.T))))
    residual = np.atleast_2d(np.cov((own - predicted).T))
    values, vectors = np.linalg.eigh(whiten @ residual @ whiten.T)  # residual share, smallest first
    weights = whiten.T @ vectors
    return 1 - values, weights**2 / (weights**2).sum(0)


def read_view(code, own):
    """Stage 96's kernel readout of the own parts from one view's code, kept per part and per direction."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, cross_val_predict

    import own_directions as O
    from nonlinear_complete import GRID

    code, own = O.standardized(code), O.standardized(own)
    predicted = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), code, own, cv=O.FOLDS)
    spectrum, shares = directions(own, predicted)
    pair = directions(own[:, PAIR], predicted[:, PAIR])[0]
    return {
        "r2": [float(v) for v in 1 - ((own - predicted) ** 2).mean(0) / own.var(0)],
        "spectrum": [float(v) for v in spectrum],
        "lost_shares": [float(v) for v in shares[:, -1]],
        "second_shares": [float(v) for v in shares[:, -2]],
        "last": float(spectrum[-1]),
        "pair": float(pair[-1]),
        "below": int((spectrum < HOLD).sum()),
    }


def one(job):
    from threadpoolctl import threadpool_limits

    label, group, path = job
    bundle = np.load(ROOT / path, allow_pickle=True)
    names = json.loads(str(bundle["meta"]))["content_factor_names"]
    own = np.asarray(bundle["z_own"], np.float64)
    row = {"group": group, "path": path, "names": names}
    with threadpool_limits(limits=1):
        for view, key in VIEWS:
            row[view] = read_view(np.asarray(bundle[key], np.float64), own)
    row["complete"] = all(min(row[v]["last"], row[v]["pair"]) >= HOLD for v, _ in VIEWS)
    return label, row


def run(workers):
    todo = codes()
    jobs = [(label, group, path) for label, (group, path, _) in todo.items()]
    report, worst = {}, 0.0
    with ProcessPoolExecutor(workers) as pool:
        for label, row in pool.map(one, jobs):
            stored = todo[label][2]
            gaps = [abs(row[v]["last"] - stored[v]["kernel"][0]) for v, _ in VIEWS]
            gaps += [abs(row[v]["pair"] - stored[v]["kernel"][1]) for v, _ in VIEWS]
            row["gate_gap"] = max(gaps)
            row["gate"] = bool(max(gaps) < 1e-6 and row["complete"] == stored["holds_kernel"])
            worst = max(worst, max(gaps))
            report[label] = row
            print(f"{label:22s} {'complete' if row['complete'] else '   -    '} last {row['T1']['last']:+.2f}/"
                  f"{row['FLAIR']['last']:+.2f} gap {max(gaps):.1e} {'ok' if row['gate'] else 'GATE FAILS'}", flush=True)
    (S / "tally.json").write_text(json.dumps(report, indent=1) + "\n")
    failed = [k for k, r in report.items() if not r["gate"]]
    print(f"G1: {len(report) - len(failed)} of {len(report)} codes repeat their stored values (largest gap {worst:.1e}): "
          f"{'passes' if not failed else 'FAILS: ' + ', '.join(failed)}")
    return 1 if failed else 0


def mean_views(row, key):
    return np.mean([row[v][key] for v, _ in VIEWS], axis=0)


def words(shares, names):
    """'mainly X' when X's share is at least .50, otherwise 'a mix' naming every part at .25 or more."""
    order = np.argsort(shares)[::-1]
    if shares[order[0]] >= MAINLY:
        return f"mainly {names[order[0]]}", names[order[0]]
    named = [names[i] for i in order if shares[i] >= NAMED]
    return "a mix (" + ", ".join(named or [names[order[0]]]) + ")", None


def read():
    report = json.loads((S / "tally.json").read_text())
    if not all(r["gate"] for r in report.values()):
        raise SystemExit("gate G1 failed: nothing is read")
    groups = {}
    for label, row in report.items():
        groups.setdefault(row["group"], []).append(label)
    names = next(iter(report.values()))["names"]
    lines = []
    out = lines.append
    reference = {}
    for group, refs in REFERENCE.items():
        if refs:
            rows = [mean_views(report[k], "r2") for g in refs for k in groups.get(g, []) if report[k]["complete"]]
            reference[group] = np.mean(rows, axis=0) if rows else None
        else:
            reference[group] = None
    out("Stage 278, part A: what each incomplete code lost (kernel readout, 1,000 test subjects; shares and R2 are the")
    out("mean of the two views; deficit = the reference group's complete codes' mean R2 minus this code's)")
    out("")
    tallies = {}
    for group in REFERENCE:
        labels = groups.get(group, [])
        incomplete = [k for k in labels if not report[k]["complete"]]
        out(f"== {group}: {len(labels)} codes, {len(incomplete)} incomplete"
            + ("" if reference[group] is not None else " (no reference: shares only)"))
        counts = {}
        for label in incomplete:
            row = report[label]
            shares = mean_views(row, "lost_shares")
            word, main = words(shares, names)
            counts[main or "mix"] = counts.get(main or "mix", 0) + 1
            below = "/".join(str(row[v]["below"]) for v, _ in VIEWS)
            cells = " ".join(f"{n[:5]} {s:.2f}" for n, s in zip(names, shares))
            text = f"   {label:20s} loses {word:42s} shares: {cells} | below .40: {below}"
            if reference[group] is not None:
                deficit = reference[group] - mean_views(row, "r2")
                top = np.argsort(deficit)[::-1][:3]
                text += " | deficits: " + ", ".join(f"{names[i]} {deficit[i]:+.2f}" for i in top)
            out(text)
        tallies[group] = (len(incomplete), counts)
        if incomplete:
            shares = np.mean([mean_views(report[k], "lost_shares") for k in incomplete], axis=0)
            out("   mean share   " + " ".join(f"{n[:5]} {s:.2f}" for n, s in zip(names, shares)))
            if reference[group] is not None:
                deficit = np.mean([reference[group] - mean_views(report[k], "r2") for k in incomplete], axis=0)
                out("   mean deficit " + " ".join(f"{n[:5]} {d:+.2f}" for n, d in zip(names, deficit)))
            out("   counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
        out("")
    primary = [k for g in PRIMARY for k in groups.get(g, []) if not report[k]["complete"]]
    other = sum(words(mean_views(report[k], "lost_shares"), names)[1] != "burden" for k in primary)
    verdict = "not one factor" if other >= 4 else "one factor (burden)" if other <= 1 else "unresolved"
    out(f"Rule T1 (primary set: {', '.join(PRIMARY)}): {other} of {len(primary)} incomplete codes do not lose mainly "
        f"burden: {verdict}")
    deficit = np.mean([reference[report[k]["group"]] - mean_views(report[k], "r2") for k in primary], axis=0)
    shares = np.mean([mean_views(report[k], "lost_shares") for k in primary], axis=0)
    out("   primary set, mean share   " + " ".join(f"{n[:5]} {s:.2f}" for n, s in zip(names, shares)))
    out("   primary set, mean deficit " + " ".join(f"{n[:5]} {d:+.2f}" for n, d in zip(names, deficit)))
    complete = np.mean([mean_views(report[k], "r2") for k in groups["main8recipe"] if report[k]["complete"]], axis=0)
    out("   main8recipe's complete codes, mean R2 " + " ".join(f"{n[:5]} {c:.2f}" for n, c in zip(names, complete)))
    summary = {"names": names, "primary_n": len(primary), "primary_not_burden": int(other), "T1": verdict,
               "primary_mean_share": [float(v) for v in shares], "primary_mean_deficit": [float(v) for v in deficit],
               "complete_mean_r2": [float(v) for v in complete],
               "groups": {g: {"incomplete": n, "counts": c} for g, (n, c) in tallies.items()}}
    (S / "tally_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (S / "tally.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=6)
    sub.add_parser("read")
    a = p.parse_args()
    sys.exit(run(a.workers) if a.what == "run" else read())


if __name__ == "__main__":
    main()
