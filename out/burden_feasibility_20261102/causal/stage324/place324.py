"""Stage 324 (rules: NOTES.md): tau by place. Within one head, does the side with more tau hold less cortex, as its regions' codes see it?

    python place324.py score OUT.json ADNI --anchors CSV --manifest CSV --freesurfer CSV --homes JSON --measure-names JSON [--jobs 16]
    python place324.py rules OUT.json [--summary rules.txt]

Five left-right pairs of regions. For each pair: how much less cortex the left holds than the right, read from the two regions' codes by a
fit made on other people, the mean over the three networks; and how much more tau (or amyloid) PET the left shows than the right in the
same areas. OUT.json holds links, intervals and counts over people, nothing per person.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import graph320 as G
import graph322 as B

SEEDS = G.SEEDS
PAIRS = ((3, 5), (4, 6), (7, 0), (9, 10), (15, 11))  # (left region, right region)
SAY = ("front", "side (temporal)", "top front", "bottom (entorhinal, temporal pole)", "top back")
FOLDS, PENALTY = 10, 10.0 ** np.arange(-1, 6)
RESAMPLES, SHUFFLES, FALSE = 4000, 200, 0.06
VARIANTS = {"T1": ("R", 0), "FLAIR": ("R", 1), "untrained": ("U", 0), "plain components": ("P", 0), "protocol": ("R", 0), "ranks": ("R", 0)}
ALONE = ("T1", "FLAIR", "untrained")  # also told for each network alone
TOLD = {"T1": "trained codes, T1", "FLAIR": "trained codes, FLAIR", "untrained": "the same networks untrained, T1", "plain components": "regions' plain components, T1",
        "protocol": "trained, T1, scan protocol also adjusted for", "ranks": "trained, T1, everything as ranks",
        "no FreeSurfer": "trained, T1, the tau difference guessed straight from the codes", "FreeSurfer": "FreeSurfer's own volumes (seen before the rules)"}


# --- the measures ----------------------------------------------------------------------------------------------------------


def pairs(homes, stems):
    """Pairs x areas: the share of each area that lies in the pair's regions, one weight for both sides. Gate: the pairs are mirror images."""
    for left, right in PAIRS:
        if homes["mirror"][left] != right or homes["mirror"][right] != left or "left" not in homes["place"][left]:
            raise SystemExit(f"regions {left} and {right} are not a left-right pair")
    of = lambda name: np.array(homes["structures"][name]["share"])  # noqa: E731
    return np.array([[(of("Left" + s)[left] + of("Right" + s)[right]) / 2 for s in stems] for left, right in PAIRS])


def less_cortex(volumes, weights):
    """People x pairs: log(cortex on the left / on the right). volumes: people x 2 sides x areas."""
    held = volumes @ weights.T
    return np.log(held[:, 0] / held[:, 1])


def more_marker(logs, weights, sizes):
    """People x pairs: the marker's mean log value on the left minus on the right; and each person's mean over all pairs and both sides."""
    w = weights * sizes
    side = logs @ (w / w.sum(1, keepdims=True)).T
    return side[:, 0] - side[:, 1], side.mean((1, 2))


def read(x, y, fold):
    """Each person's y read from x by ridge regression fitted on the other folds' people who have y (nan: unknown); the penalty is the one
    with the smallest leave-one-out error among them."""
    out = np.full(len(x), np.nan)
    for f in np.unique(fold):
        learn, ask = (fold != f) & np.isfinite(y), fold == f
        mean, sd = x[learn].mean(0), x[learn].std(0)
        sd = np.where(sd > 1e-12, sd, 1)
        a, b = (x[learn] - mean) / sd, y[learn] - y[learn].mean()
        u, d, v = np.linalg.svd(a, full_matrices=False)
        keep = d**2 / (d**2 + PENALTY[:, None])
        left = (b[:, None] - (u * (u.T @ b)) @ keep.T) / (1 - 1 / len(b) - u**2 @ keep.T)
        best = PENALTY[(left**2).sum(0).argmin()]
        out[ask] = (x[ask] - mean) / sd @ (v.T @ (d / (d**2 + best) * (u.T @ b)))
    return out


# --- the links -------------------------------------------------------------------------------------------------------------


def resamples(n, count, *key):
    """How often each person is drawn: first everyone once, then ``count`` resamples of n people."""
    rng = np.random.default_rng([324, *key])
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=count)])


def correlations(e, counts):
    n, k = e.shape
    i, j = np.triu_indices(k)
    e = e - e.mean(0)
    mean = counts @ e / n
    flat = counts @ (e[:, i] * e[:, j]) / n - mean[:, i] * mean[:, j]
    c = np.empty((len(counts), k, k))
    c[:, i, j] = c[:, j, i] = flat
    d = np.sqrt(np.einsum("bii->bi", c))
    return c / (d[:, :, None] * d[:, None, :])


def beyond(t):
    """Tables (tissue of one pair x marker of another): how far the same-pair links exceed what one cause of the whole side would make.
    Such a cause gives row effect x column effect, so t[i, i] t[j, j] = t[i, j] t[j, i] for any two pairs (Spearman's rule for one
    hidden cause). The root of the first product's mean minus the root of the second's, signs kept: a difference of correlations."""
    i, j = np.triu_indices(t.shape[-1], 1)
    root = lambda v: np.sign(v) * np.sqrt(np.abs(v))  # noqa: E731
    return root((t[:, i, i] * t[:, j, j]).mean(1)) - root((t[:, i, j] * t[:, j, i]).mean(1))


def beside(x, y, xy):
    """The link x once its rival is adjusted for: x and y are minus the correlations with the tissue, xy the two markers' correlation."""
    return (x - y * xy) / np.sqrt((1 - y**2) * (1 - xy**2))


def links(tissue, tau, counts, z, amyloid=None):
    """Every link in every resample, positive when more marker goes with less tissue: resamples x pairs, or resamples for ``place``."""
    e, _ = G.residual(np.column_stack([tissue, tau] + ([] if amyloid is None else [amyloid])), z)
    c, k = correlations(e, counts), len(PAIRS)
    same = lambda a, b: np.einsum("bii->bi", c[:, a * k : (a + 1) * k, b * k : (b + 1) * k])  # noqa: E731
    out = {"tau": -same(0, 1), "place": beyond(-c[:, :k, k : 2 * k])}
    if amyloid is not None:
        a, both = -same(0, 2), same(1, 2)
        out |= {"amyloid": a, "difference": out["tau"] - a, "tau beside amyloid": beside(out["tau"], a, both), "amyloid beside tau": beside(a, out["tau"], both)}
    return out


def told(values):
    """Estimate, 95% interval and standard error over the resamples; each pair's estimate where there are pairs."""
    pooled = values if values.ndim == 1 else values.mean(1)
    low, high = np.percentile(pooled[1:], [2.5, 97.5])
    out = {"link": round(float(pooled[0]), 4), "low": round(float(low), 4), "high": round(float(high), 4), "se": round(float(pooled[1:].std()), 4)}
    if values.ndim > 1:
        out["pairs"] = values[0].round(4).tolist()
        out["pair intervals"] = np.percentile(values[1:], [2.5, 97.5], axis=0).round(4).T.tolist()
    return out


# --- the report ------------------------------------------------------------------------------------------------------------


def marks(adni, ids, days, stems):
    """People x 2 sides x areas of log PET for tau and amyloid (nan: none within a year of the scan), and who counts as amyloid positive."""
    import more_labels as ML

    names = [f"CTX_{side}_{s.upper()}_SUVR" for side in ("LH", "RH") for s in stems]
    whole = lambda one: lambda row: v if None not in (v := [one(c)(row) for c in names]) else None  # noqa: E731
    good = lambda c: lambda row: ML.positive_log(row.get(c)) if (row.get("qc_flag") or "").strip() == "2" else None  # noqa: E731
    out = {}
    for name, path, value in (("tau", adni / "stage146" / "tables" / "tau_pet.csv", whole(ML.tau_value)),
                              ("amyloid", adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", whole(good))):
        rows = ML.rows_by_subject(path, ("SCANDATE",))
        found = [B.nearest(rows.get(s, []), t, -B.NEAR, B.NEAR, value)[0] for s, t in zip(ids, days)]
        out[name] = np.array([v if isinstance(v, list) else [np.nan] * len(names) for v in found], float).reshape(len(ids), 2, len(stems))
    status = lambda row: (float(row["AMYLOID_STATUS"]) if (row.get("AMYLOID_STATUS") or "").strip() in ("0", "1", "0.0", "1.0") else None) if whole(good)(row) else None  # noqa: E731
    out["positive"] = np.array([B.nearest(rows.get(s, []), t, -B.NEAR, B.NEAR, status)[0] for s, t in zip(ids, days)], float)
    return out


def gather(a):
    """The people with age, sex and APOE4 (stage 322's), their PET by side and area, and FreeSurfer's cortex volumes by side and area."""
    import biomarker_graph as BG
    import shared_measures as SM

    adni, homes = Path(a.adni), json.loads(Path(a.homes).read_text())
    p = B.cohort(a)
    ids = np.concatenate([np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in G.SPLITS])[p.rows]
    main = BG.main_subjects(a.anchors, a.manifest)
    code = {v: k for k, v in json.loads(Path(a.measure_names).read_text()).items()}
    stems = [s[4:] for s in homes["structures"] if s.startswith("Left") and f"{s} thick" in code]  # cortical areas have a thickness
    raw, _, _ = SM.raw_measures(a.anchors, a.freesurfer)
    volumes = np.array([[[raw[s][1].get(code[f"{side}{x} vol"], np.nan) if s in raw else np.nan for x in stems] for side in ("Left", "Right")] for s in ids], float)
    volumes[~np.isfinite(volumes).all((1, 2))] = np.nan
    pet = marks(adni, ids, [main[s][0] for s in ids], stems)
    weights, sizes = pairs(homes, stems), np.nanmean(volumes, (0, 1))
    tau, amyloid = (more_marker(pet[m], weights, sizes) for m in ("tau", "amyloid"))
    return SimpleNamespace(rows=p.rows, z=p.z, protocol=p.protocol, stems=stems, weights=weights, cortex=less_cortex(volumes, weights), tau=tau[0], tau_level=tau[1],
                           amyloid=amyloid[0], amyloid_level=amyloid[1], positive=pet["positive"])


def one(name, tissue, p, groups, counts):
    """All links for one version of the tissue numbers (people x pairs)."""
    out, ranks = {}, name == "ranks"
    turn = lambda v: np.column_stack([B.normal_scores(c) for c in v.T]) if ranks else v  # noqa: E731
    for group, who in groups.items():
        use = np.isfinite(tissue[who]).all(1)
        rows, w = who[use], counts[group]
        if not use.all():
            w = resamples(len(rows), len(w) - 1, len(rows))
        z = [p.z[rows], p.tau_level[rows, None]] + ([p.protocol[rows]] if name == "protocol" else [])
        amyloid = None
        if group != "tau":
            z, amyloid = z + [p.amyloid_level[rows, None]], turn(p.amyloid[rows])
        got = links(turn(tissue[rows]), turn(p.tau[rows]), w, np.column_stack(z), amyloid)
        out[group] = {"people": len(rows), **{k: told(v) for k, v in got.items()}}
    return out


def false_alarms(tissue, p, who, part):
    """With each person given another person's tau: is a link, or a place, found?"""
    out, w = [], resamples(len(who), 1000, 9)
    for i in part:
        mix = np.random.default_rng([324, 7, i]).permutation(who)
        got = links(tissue[who], p.tau[mix], w, np.column_stack([p.z[who], p.tau_level[mix]]))
        out.append([told(got["tau"])["low"] > 0, told(got["place"])["low"] > 0])
    return out


def score(out, a):
    import score263 as S263
    from joblib import Parallel, delayed

    t0, adni = time.time(), Path(a.adni)
    p = gather(a)
    has, both = np.isfinite(p.tau).all(1), np.isfinite(p.tau).all(1) & np.isfinite(p.amyloid).all(1)
    learn = np.isfinite(p.cortex).all(1)
    groups = {"tau": np.flatnonzero(has), "both": np.flatnonzero(both), "with amyloid": np.flatnonzero(both & (p.positive == 1)), "without amyloid": np.flatnonzero(both & (p.positive == 0))}
    facts = {"everyone": len(p.rows), "with FreeSurfer": int(learn.sum()), **{k: len(v) for k, v in groups.items()}, "tau and FreeSurfer": int((has & learn).sum()), "areas a side": len(p.stems)}
    print(f"PEOPLE {facts} ({time.time() - t0:.0f} s)", flush=True)
    fold = np.random.default_rng([324, 1]).permutation(len(p.rows)) % FOLDS
    counts = {k: resamples(len(v), a.resamples, i) for i, (k, v) in enumerate(groups.items())}

    tissue, guess = {}, []
    for name, (arm, view) in VARIANTS.items():
        path, seeds = G.CODES[arm]
        for s in seeds:
            if (arm, view, s) not in tissue:
                code = S263.load_code(adni / path.format(s), adni / "bank_n4_96")[view][p.rows]
                if code.shape[1] % G.REGIONS:
                    raise SystemExit(f"{path.format(s)}: {code.shape[1]} units for {G.REGIONS} regions")
                units = code.shape[1] // G.REGIONS
                block = lambda r: code[:, r * units : (r + 1) * units]  # noqa: E731, B023
                both_codes = [np.column_stack([block(left), block(right)]) for left, right in PAIRS]
                tissue[arm, view, s] = np.column_stack([read(x, p.cortex[:, i], fold) for i, x in enumerate(both_codes)])
                if (arm, view) == VARIANTS["T1"]:
                    guess.append(-np.column_stack([read(x, p.tau[:, i], fold) for i, x in enumerate(both_codes)]))

    todo = []
    for name, (arm, view) in VARIANTS.items():
        seeds = G.CODES[arm][1]
        todo.append((name, "together", np.mean([tissue[arm, view, s] for s in seeds], 0)))
        todo += [(name, s, tissue[arm, view, s]) for s in seeds if name in ALONE]
    first = todo[0][2]
    todo += [("no FreeSurfer", "together", np.mean(guess, 0)), ("FreeSurfer", "together", p.cortex)]
    follow = lambda x: [round(float(np.corrcoef(x[learn, i], p.cortex[learn, i])[0, 1]), 4) for i in range(len(PAIRS))]  # noqa: E731
    print(f"READS {np.mean(follow(first)):.2f} ({time.time() - t0:.0f} s)", flush=True)
    run = Parallel(n_jobs=a.jobs, backend="loky")
    done = run(delayed(one)(name, x, p, groups, counts) for name, _, x in todo)
    parts = [range(i, min(i + 10, a.shuffles)) for i in range(0, a.shuffles, 10)]
    false = np.array([r for part in run(delayed(false_alarms)(first, p, groups["tau"], part) for part in parts) for r in part])
    report = {"people": facts, "pairs": [list(x) for x in PAIRS], "areas": {s: p.weights[:, i].round(2).tolist() for i, s in enumerate(p.stems)}, "false": false.mean(0).round(4).tolist(),
              "variants": {}}
    for (name, s, x), got in zip(todo, done):
        report["variants"].setdefault(name, {})[str(s)] = {"reads": follow(x), "groups": got}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules (NOTES.md) --------------------------------------------------------------------------------------------------


def found(link):
    """"yes" when the interval lies above 0, "reversed" when it lies below 0, else "no"."""
    return "yes" if link["low"] > 0 else "reversed" if link["high"] < 0 else "no"


def rules(report):
    v, main = report["variants"], report["variants"]["T1"]["together"]["groups"]
    lines, words = [f"people: {report['people']}", f"false alarms with tau shuffled between people: link {report['false'][0]:.3f}, place {report['false'][1]:.3f}"], {}
    if max(report["false"]) > FALSE:
        return lines + [f"NOT READ: more false alarms than {FALSE}"], {"read": "no"}
    say = lambda x: f"{x['link']:+.3f} [{x['low']:+.3f} to {x['high']:+.3f}]"  # noqa: E731
    reads = float(np.mean(v["T1"]["together"]["reads"]))
    lines.append(f"the codes' numbers follow FreeSurfer's left-right difference with r {reads:.2f} on average (pairs: {v['T1']['together']['reads']})")
    for key, group, link, ask in (("side", "tau", "tau", "1. Does the side with more tau hold less tissue?"), ("marker", "both", "difference", "2. Tau rather than amyloid (tau's link minus amyloid's)?"),
                                  ("place", "tau", "place", "3. The same place, beyond the whole side?")):
        x, word = main[group][link], found(main[group][link])
        could, least = reads * v["FreeSurfer"]["together"]["groups"][group][link]["link"], 2.8 * x["se"]  # what codes that read this well should show, if FreeSurfer's link is the true one
        if word == "no":
            word = "no, though a link of the size expected would have been found" if could > least else "cannot tell: codes that read this well were unlikely to show it"
        words[key] = word
        alone = {n: sum(found(v[n][str(s)]["groups"][group][link]) == "yes" for s in SEEDS) for n in ("T1", "FLAIR")}
        lines.append(f"{ask} {word.upper()}. {say(x)}; expected {could:+.3f}, smallest found 4 times in 5 {least:.3f}; yes in {alone['T1']} of 3 T1 networks alone, {alone['FLAIR']} of 3 FLAIR")
    cautions = [TOLD[n] for n in ("protocol", "ranks") if words["side"] == "yes" and found(v[n]["together"]["groups"]["tau"]["tau"]) != "yes"]
    words["caution"] = "; ".join(cautions) or "none"
    lines += ["caution, the link of 1 is not found with: " + words["caution"], ""]
    for name in TOLD:
        got = v[name]["together"]
        lines.append(f"{TOLD[name]} (follow FreeSurfer with r {np.mean(got['reads']):.2f})")
        for group, link in (("tau", "tau"), ("tau", "place"), ("both", "tau"), ("both", "amyloid"), ("both", "difference"), ("both", "tau beside amyloid"), ("both", "amyloid beside tau"),
                            ("with amyloid", "tau"), ("without amyloid", "tau"), ("without amyloid", "amyloid")):
            x = got["groups"][group][link]
            lines.append(f"   {group:16s} {link:19s} {found(x):8s} {say(x)}" + ("   networks alone " + ", ".join(f"{v[name][str(s)]['groups'][group][link]['link']:+.3f}" for s in SEEDS) if name in ALONE else ""))
        lines.append("   tau, pair by pair: " + "; ".join(f"{s} {x:+.2f}" for s, x in zip(SAY, got["groups"]["tau"]["tau"]["pairs"])))
    return lines, words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    s.add_argument("adni")
    for name in ("--anchors", "--manifest", "--freesurfer", "--homes", "--measure-names"):
        s.add_argument(name, required=True)
    s.add_argument("--jobs", type=int, default=16)
    s.add_argument("--resamples", type=int, default=RESAMPLES)
    s.add_argument("--shuffles", type=int, default=SHUFFLES)
    r = sub.add_parser("rules")
    r.add_argument("report")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.do == "score":
        import place324  # by its name, so that the workers find these functions

        return place324.score(a.out, a)
    lines, words = rules(json.loads(Path(a.report).read_text()))
    text = "\n".join([*lines, "", "WORDS " + json.dumps(words)])
    print(text)
    if a.summary:
        Path(a.summary).write_text(text + "\n")


if __name__ == "__main__":
    main()
