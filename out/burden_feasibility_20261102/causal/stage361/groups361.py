"""Stage 361 (rules: NOTES.md): the group rule on ADNI. No training.

    python groups361.py score OUT.json ADNI --homes JSON --anchors CSV --manifest CSV --freesurfer CSV --measure-names JSON [--jobs 16]
    python groups361.py rules OUT.json --homes JSON [--summary rules.txt]

Which regions an outcome can't do without (group_regions.py), beside stage 320's rule on the same outcomes: FreeSurfer measures whose
region is known, whole lobes, both also with noise added, then the biomarkers of stage 322 and cognition.
OUT.json holds named regions, shares and counts over people, nothing per person.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import graph320 as G
import graph322 as N
import group_regions as M

SEEDS, REGIONS, K = G.SEEDS, G.REGIONS, G.K
TESTS = ("plain", "sensitive")
PARTS = (0.04, 0.08, 0.16)  # the share of a weakened outcome that all regions together explain
COPIES = {"measures": 3, "lobes": 20}  # draws of the noise for each outcome and share
SMALL = {"measures": 4, "lobes": 8}  # a small group: a structure sits in 1 to 3 regions, a lobe pair in 5 to 8
PLACE = 8  # a place, for an outcome whose region is not known: at most half the brain
SHUFFLES, ALARMS = 1000, 0.065
MARKER = "ptau217"
KINDS = ("thick", "vol", "area")
LOBES = {
    "temporal": ("Entorhinal", "Parahippocampal", "Fusiform", "InferiorTemporal", "MiddleTemporal", "SuperiorTemporal", "TransverseTemporal", "TemporalPole"),
    "frontal": ("SuperiorFrontal", "ParsOpercularis", "ParsTriangularis", "ParsOrbitalis", "LateralOrbitofrontal", "MedialOrbitofrontal", "Precentral"),
    "parietal": ("SuperiorParietal", "InferiorParietal", "Supramarginal", "Postcentral", "Precuneus"),
    "occipital": ("LateralOccipital", "Lingual", "Cuneus", "Pericalcarine")}
FEW, TRUSTED, UNTRUSTED = 30, (0.80, 0.10), (0.60, 0.25)
FINDS, OLD_FINDS = 10, 105  # measures whose right region stage 320's rule names among at most 4
FIXES, HELPS, ABOVE = 0.30, 0.10, 0.20


# --- the outcomes ----------------------------------------------------------------------------------------------------------


def lobe_members(names):
    """Each lobe and kind of measure, both sides together: the places of its measures in ``names``. Lobes with one structure are left out."""
    out = {}
    for lobe, structures in LOBES.items():
        for kind in KINDS:
            mine = [j for j, name in enumerate(names) if name.endswith(f" {kind}") and name.removeprefix("Left").removeprefix("Right").split(" ")[0] in structures]
            if len({names[j].removeprefix("Left").removeprefix("Right") for j in mine}) > 1:
                out[f"{lobe} {kind}"] = mine
    return out


def weakened(clean, strength, part, copies, z, key):
    """Each outcome with noise added so that all regions explain ``part`` of it, and which outcome each column comes from. Outcomes the
    regions explain less of are left out."""
    of, out = [], []
    for j in np.flatnonzero(np.asarray(strength) >= part):
        for c in range(copies):
            noise = G.residual(np.random.default_rng([361, key, round(100 * part), int(j), c]).standard_normal((len(clean), 1)), z)[0][:, 0]
            of.append(int(j))
            out.append(math.sqrt(part / strength[j]) * clean[:, j] + math.sqrt(1 - part / strength[j]) * noise)
    return of, np.column_stack(out) if out else np.zeros((len(clean), 0))


def explains(runs, y, z, k):
    """What z leaves of each outcome: the share each region explains by itself and all of them together, adjusted for the number of columns,
    as the median over the runs."""
    each, every = zip(*(G.one(x, y, z, [None], k, False)[0] for x in runs))
    return np.median(each, 0), np.median(every, 0)


def groups(runs, y, z, k, test, draws=(None,)):
    """The regions named for each outcome, with everyone (None) and in each subset of people in turn; and the p-values of all regions together."""
    out, ps = [], []
    for rows in draws:
        rows = slice(None) if rows is None else rows
        named, p = M.name_groups([x[rows] for x in runs], y[rows], z[rows], k=k, test=test)
        out += [np.flatnonzero(g).tolist() for g in named]
        ps += p.tolist()
    return out, ps


def against_least_squares(runs, y, z, tries=25):
    """The largest difference between the group rule's steps and plain least squares, for random outcomes and random regions outside."""
    rng, off = np.random.default_rng(361), 0.0
    fit = lambda c, on: c - on @ np.linalg.lstsq(on, c, rcond=None)[0]  # noqa: E731
    base, region = np.column_stack([np.ones(len(z)), z]), np.arange(REGIONS * K) // K
    for _ in range(tries):
        x, v, outside = runs[rng.integers(len(runs))], y[:, rng.integers(y.shape[1])], np.sort(rng.permutation(REGIONS)[: rng.integers(1, REGIONS)])
        ((gram, with_y),), _ = M.prepare([x], v[:, None], z)
        now = gram, with_y[:, 0]
        for i, r in enumerate(outside):
            now = M.add_region(*now, int(r) - i, K)
        bx, by = (fit(c, base) for c in (x, v))
        bx, by = bx / np.linalg.norm(bx, axis=0), by / np.linalg.norm(by)
        there = np.isin(region, outside)
        inside, left = fit(bx[:, ~there], bx[:, there]), fit(by, bx[:, there])
        off = max(off, float(np.abs(inside.T @ inside - now[0]).max()), float(np.abs(inside.T @ left - now[1]).max()))
    return off


# --- the report --------------------------------------------------------------------------------------------------------------


def score(out, a):
    import score232 as S232
    import score263 as S263
    from joblib import Parallel, delayed

    t0, adni, homes = time.time(), Path(a.adni), json.loads(Path(a.homes).read_text())
    p = N.cohort(a)
    old, count = p.old, lambda m: int(np.sum(m))  # noqa: E731
    has, bank = np.isfinite(p.markers), adni / "bank_n4_96"
    facts = {"with every measure": len(old.rows), "both scans, age, sex and APOE4": len(p.rows), "ten scores": count(p.tested), **{name: count(has[:, j]) for j, name in enumerate(N.MARKERS)}}
    print(f"PEOPLE {facts} ({time.time() - t0:.0f} s)", flush=True)

    n_train, codes = len(np.load(bank / "train_ids.npy", allow_pickle=True)), {}
    for arm, (path, seeds) in G.CODES.items():
        for s in seeds:
            raw = S263.load_code(adni / path.format(s), bank)
            for k in {k for c, _, k, _ in G.VARIANTS.values() if c == arm}:
                codes[arm, s, k] = G.cut(raw, k, n_train)[0]
    before = json.loads((adni / "stage317" / "score.json").read_text())
    words = json.loads(Path(a.measure_names).read_text())
    asked = [before["names"][j] for j in before["tables"]["whole"]["readable"]]
    known, y = G.outcomes(old, codes["R", SEEDS[0], K][1][old.rows], homes["structures"], [(old.names.index(c), words[c]) for c in asked if c in old.names])
    names = [words[old.names[j]] for j, _ in known]
    share = np.array([homes["structures"][s]["share"] for _, s in known])
    right = share >= G.RIGHT
    wrong = ~right & (np.array([homes["structures"][s]["within_10mm"] for _, s in known]) < G.NEAR)

    # the outcomes: every measure, every lobe, and both with noise added
    main = [codes["R", s, K][0][old.rows] for s in SEEDS]
    lobes = lobe_members(names)
    clean = {"measures": G.residual(y["measures"], old.z)[0]}
    clean["lobes"] = G.residual(np.column_stack([clean["measures"][:, js].sum(1) for js in lobes.values()]), old.z)[0]
    strength = {what: explains(main, v, old.z, K)[1] for what, v in clean.items()}
    asks, of = dict(clean), {what: list(range(v.shape[1])) for what, v in clean.items()}
    for i, what in enumerate(clean):
        for part in PARTS:
            of[f"{what} {part:.0%}"], asks[f"{what} {part:.0%}"] = weakened(clean[what], strength[what], part, COPIES[what], old.z, i)
    noise = lambda v, z, key: np.column_stack([G.residual(v[:, None], z)[0][np.random.default_rng([361, 9, key, i]).permutation(len(v)), 0] for i in range(SHUFFLES)])  # noqa: E731

    off = against_least_squares(main, y["measures"], old.z)
    print(f"TEST the steps equal least squares to {off:.1e}", flush=True)
    if off > 1e-9:
        raise SystemExit("the steps are not least squares")

    todo = []

    def ask(key, runs, v, z, k, chunk=20):
        for test in TESTS:
            todo.extend(((test, *key), groups, (runs, v[:, i : i + chunk], z, k, test)) for i in range(0, v.shape[1], chunk))

    everything = np.column_stack(list(asks.values()))
    draws = [np.sort(np.random.default_rng([320, 0, r]).choice(len(old.rows), round(G.PART * len(old.rows)), replace=False)) for r in range(G.DRAWS)]  # stage 320's
    for s, x in zip(SEEDS, main):
        todo.extend((("current", s), G.one, (x, everything, old.z, draws[i : i + 5], K, False)) for i in range(0, G.DRAWS, 5))
    base = {"clinical": old.z, "protocol": np.column_stack([old.z, old.protocol])}
    for name, (arm, view, k, adjust) in G.VARIANTS.items():
        runs = [codes[arm, s, k][view][old.rows] for s in G.CODES[arm][1]]
        for what, v in asks.items():
            if what == "measures" or name in ("R", "FLAIR"):
                ask((name, what), runs, v, base[adjust], k, 20 if k <= K else 4)
    ask(("noise", "cognition"), main, noise(old.cognition, old.z, 0), old.z, K, 100)

    # the biomarkers and cognition, where the region is not known
    wide, marked = np.column_stack([p.z, p.protocol]), {}
    outcomes = {name: (has[:, j], N.normal_scores(p.markers[has[:, j], j])) for j, name in enumerate(N.MARKERS)}
    outcomes["cognition"] = (p.tested, S232.composite(p.today[p.tested], names=list(N.SCORES))[0])
    for j, (name, (use, v)) in enumerate(outcomes.items()):
        for view, label, z in ((0, "T1", p.z), (1, "FLAIR", p.z), (0, "scanner", wide)):
            runs = [codes["R", s, K][view][p.rows[use]] for s in SEEDS]
            each, every = explains(runs, v[:, None], z[use], K)
            marked.setdefault(name, {})[label] = {"each": each[0].round(4).tolist(), "all": round(float(every[0]), 4)}
            ask((label, name), runs, v[:, None], z[use], K)
            if label != "scanner":
                some = N.subsets(count(use), 361, j)
                todo.extend(((test, f"{label} subsets", name), groups, (runs, v[:, None], z[use], K, test, some[i : i + 10])) for test in TESTS for i in range(0, len(some), 10))
        if name == MARKER:
            ask(("noise", name), [codes["R", s, K][0][p.rows[use]] for s in SEEDS], noise(v, p.z[use], 1), p.z[use], K, 100)

    done = Parallel(n_jobs=a.jobs, backend="loky")(delayed(f)(*args) for _, f, args in todo)
    got, old_rule = {}, {s: [] for s in SEEDS}
    for (key, _, _), res in zip(todo, done):
        if key[0] == "current":
            old_rule[key[1]].extend(d[1] for d in res)
        else:
            got.setdefault(key, [[], []])
            got[key][0].extend(res[0])
            got[key][1].extend(res[1])
    print(f"GROUPS {sum(len(g) for g, _ in got.values())} and {sum(len(d) for d in old_rule.values())} graphs ({time.time() - t0:.0f} s)", flush=True)

    kept = np.array([np.mean(old_rule[s], 0) for s in SEEDS]).round(3)  # seeds x outcomes x regions
    ref = np.array(json.loads((adni / "stage320" / "score.json").read_text())["variants"]["R"]["share"])[:, : len(names)]
    worst = float(np.abs(kept[:, : len(names)] - ref).max())
    print(f"GATE stage 320's shares for the {len(names)} measures again, largest difference {worst:.4f}", flush=True)
    if worst > 1e-9:
        raise SystemExit("stage 320's links are not reproduced")
    at, current = 0, {}
    for what, v in asks.items():
        current[what] = [np.flatnonzero(g).tolist() for g in G.linked(kept[:, at : at + v.shape[1]])]
        at += v.shape[1]
    report = {"people": facts, "test": off, "measures": names, "right": right.astype(int).tolist(), "wrong": wrong.astype(int).tolist(), "lobes": lobes, "of": of,
              "strength": {what: v.round(4).tolist() for what, v in strength.items()}, "current": current, "groups": {test: {} for test in TESTS}, "noise": {test: {} for test in TESTS},
              "markers": marked}
    for (test, name, what), (g, ps) in got.items():
        if name == "noise":
            report["noise"][test][what] = {"named": float(np.mean([len(x) > 0 for x in g])), "a place": float(np.mean([0 < len(x) <= PLACE for x in g]))}
        elif what not in marked:
            report["groups"][test].setdefault(name, {})[what] = g
        elif name.endswith("subsets"):
            held = np.array([np.isin(range(REGIONS), x) for x in g])
            report["markers"][what].setdefault(name, {})[test] = {"each": held.mean(0).round(3).tolist(), "a place": float(np.mean([0 < len(x) <= PLACE for x in g]))}
        else:
            report["markers"][what][name][test] = {"group": g[0], "p": float(f"{ps[0]:.3g}")}
    new = Path(f"{out}.new")
    new.write_text(json.dumps(report) + "\n")
    new.replace(out)
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules -----------------------------------------------------------------------------------------------------------------


def quality(found, right, wrong, most):
    """How good the groups of at most ``most`` regions are. found: lists of regions; right, wrong: outcomes x regions."""
    small = [j for j, g in enumerate(found) if 0 < len(g) <= most]
    miss = lambda j: math.comb(REGIONS - int(right[j].sum()), len(found[j])) / math.comb(REGIONS, len(found[j]))  # noqa: E731, a random group holds no right one
    hit = [bool(right[j, found[j]].any()) for j in small]
    named = sum(len(found[j]) for j in small)
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")  # noqa: E731
    return {"outcomes": len(found), "silent": sum(not g for g in found), "small": len(small), "finds": sum(hit), "right one": mean(hit), "by chance": mean([1 - miss(j) for j in small]),
            "only wrong": mean([bool(wrong[j, found[j]].all()) for j in small]), "size": mean([len(found[j]) for j in small]),
            "regions right": sum(int(right[j, found[j]].sum()) for j in small) / max(named, 1), "regions wrong": sum(int(wrong[j, found[j]].sum()) for j in small) / max(named, 1),
            "regions by chance": sum(len(found[j]) * right[j].mean() for j in small) / max(named, 1)}


def trust(q):
    if q["small"] < FEW:
        return "too few small groups"
    if q["right one"] >= TRUSTED[0] and q["only wrong"] <= TRUSTED[1]:
        return "trusted"
    return "not trusted" if q["right one"] < UNTRUSTED[0] or q["only wrong"] > UNTRUSTED[1] else "mixed"


def verdicts(sc):
    right, wrong = (np.array(sc[k], dtype=bool) for k in ("right", "wrong"))
    keys = {"measures": (right, wrong)}
    lobe = np.array([right[js].any(0) for js in sc["lobes"].values()])
    keys["lobes"] = (lobe, ~lobe & np.array([wrong[js].all(0) for js in sc["lobes"].values()]))
    out = {"quality": {}}
    for what, of in sc["of"].items():
        kind = what.split(" ")[0]
        r, w = (k[of] if len(of) else k[:0] for k in keys[kind])
        found = {"current": sc["current"][what], **{f"{test} {name}": v[what] for test in TESTS for name, v in sc["groups"][test].items() if what in v}}
        found.update({f"current, else {test}": [a or b for a, b in zip(found["current"], found[f"{test} R"])] for test in TESTS})
        for most in sorted({SMALL[kind], PLACE}):
            out["quality"][what, most] = {name: quality(g, r, w, most) for name, g in found.items()}
    first = out["quality"]["measures", SMALL["measures"]]
    out["A"] = {test: {"word": trust(first[f"{test} R"]), "finds": first[f"{test} R"]["finds"],
                       "against": "more" if first[f"{test} R"]["finds"] >= OLD_FINDS + FINDS else "fewer" if first[f"{test} R"]["finds"] <= OLD_FINDS - FINDS else "as many"} for test in TESTS}

    weak = out["quality"]["lobes 8%", SMALL["lobes"]]
    share = {k: weak[k]["finds"] / max(weak[k]["outcomes"], 1) for k in ("current", "plain R", "sensitive R")}
    gain, extra = share["sensitive R"] - share["current"], weak["sensitive R"]["regions right"] - weak["sensitive R"]["regions by chance"]
    out["B"] = {"finds": share, "gain": gain, "above chance": extra, "word": "no help" if extra < ABOVE or gain < HELPS else "fixes it" if gain >= FIXES else "helps"}

    m = sc["markers"][MARKER]
    strength = m["T1"]["all"]
    part = min(PARTS, key=lambda q: abs(q - strength))
    test = "plain" if strength >= PARTS[-1] else "sensitive"
    judged = {kind: out["quality"][f"{kind} {part:.0%}", PLACE][f"{test} R"] for kind in SMALL}
    good = {"measures": judged["measures"]["right one"] >= max(TRUSTED[0], judged["measures"]["by chance"] + ABOVE),
            "lobes": judged["lobes"]["regions right"] >= judged["lobes"]["regions by chance"] + ABOVE}
    enough = [kind for kind, q in judged.items() if q["small"] >= FEW]
    group, alarms = m["T1"][test]["group"], sc["noise"][test][MARKER]["named"]
    same = lambda other: len(set(group) & set(other)) / max(len(set(group) | set(other)), 1) >= 0.5  # noqa: E731
    place = lambda g: 0 < len(g) <= PLACE  # noqa: E731
    word = "no link" if not group else "a place" if place(group) else "can't say where"
    read = "not read: shuffled p-tau217 is named too often" if alarms > ALARMS else "described only: too few small groups at this strength where the answer is known" if not enough else \
        "read" if all(good[kind] for kind in enough) else "described only: at this strength small groups are not good enough where the answer is known"
    out["C"] = {"word": word, "read": read, "group": group, "test": test, "strength": strength, "judged at": part, "judged": judged, "good": good, "alarms": alarms,
                "scanner": bool(place(group) and not (place(m["scanner"][test]["group"]) and same(m["scanner"][test]["group"]))), "FLAIR": bool(place(group) and place(m["FLAIR"][test]["group"]) and same(m["FLAIR"][test]["group"]))}
    return out


def rules(path, homes, summary=None):
    sc, key = json.loads(Path(path).read_text()), json.loads(Path(homes).read_text())
    v, place = verdicts(sc), [f"g{i:02d} ({w})" for i, w in enumerate(key["place"])]
    say = lambda g: "nothing" if not g else f"{len(g)}: " + (", ".join(place[r] for r in g) if len(g) <= PLACE else "all but " + (", ".join(place[r] for r in range(REGIONS) if r not in g) or "none"))  # noqa: E731
    lines = ["== Stage 361: naming groups of regions on ADNI", f"people: {sc['people']}"]
    for test, a in v["A"].items():
        lines.append(f"A. known places, {test} version: {a['word'].upper()}; the right region in a small group for {a['finds']} of {len(sc['measures'])} measures, {a['against']} than stage 320's {OLD_FINDS}".replace("as many than", "as many as"))
    b, c = v["B"], v["C"]
    lines.append(f"B. blind spot, lobes at 8%: {b['word'].upper()}; a right region named (at most {PLACE}) by the current rule {b['finds']['current']:.0%}, plain {b['finds']['plain R']:.0%}, sensitive {b['finds']['sensitive R']:.0%}; "
                 f"the sensitive version's regions are right {b['above chance']:+.2f} more often than random ones")
    lines.append(f"C. p-tau217: {c['word'].upper()} [{c['read']}]" + ("; the scanner could explain it" if c["scanner"] else "") + ("; FLAIR agrees" if c["FLAIR"] else "; FLAIR does not name the same place" if c["word"] == "a place" else ""))
    one, lobe = c["judged"]["measures"], c["judged"]["lobes"]
    lines.append(f"   the regions explain {c['strength']:.1%} of it, so the {c['test']} version is read and judged at {c['judged at']:.0%}: single measures get a small group in {one['small']} of {one['outcomes']}, holding a right region in {one['right one']:.0%} "
                 f"(random groups {one['by chance']:.0%}); lobes in {lobe['small']} of {lobe['outcomes']}, their regions right in {lobe['regions right']:.0%} (random {lobe['regions by chance']:.0%}); shuffled: something named in {c['alarms']:.1%}")
    lines.append("quality of the small groups: outcomes, silent, small groups | hold a right region (random groups) | hold only wrong ones | regions a group | regions right (random), wrong | right region found")
    for (what, most), by in v["quality"].items():
        lines.append(f"-- {what}, at most {most} regions")
        lines += [f"   {name:23s} {q['outcomes']:4d} {q['silent']:4d} {q['small']:4d} | {q['right one']:.2f} ({q['by chance']:.2f}) | {q['only wrong']:.2f} | {q['size']:.1f} | {q['regions right']:.2f} ({q['regions by chance']:.2f}), {q['regions wrong']:.2f} | {q['finds']}" for name, q in by.items()]
    lines.append(f"noise: something named, a place named: {sc['noise']}")
    for name, m in sc["markers"].items():
        lines.append(f"-- {N.MARKERS.get(name, name)} ({sc['people'].get(name, sc['people']['ten scores'])} people)")
        for label in ("T1", "FLAIR", "scanner"):
            top = np.argsort(m[label]["each"])[::-1][:5]
            lines.append(f"   {label}: all regions explain {m[label]['all']:.3f}, alone " + ", ".join(f"g{r:02d} {m[label]['each'][r]:.3f}" for r in top))
            lines += [f"      {test}: {say(m[label][test]['group'])} (p {m[label][test]['p']})" + (f"; in 80% subsets a place {m[f'{label} subsets'][test]['a place']:.0%}, regions " + ", ".join(f"g{r:02d} {m[f'{label} subsets'][test]['each'][r]:.2f}" for r in np.argsort(m[f'{label} subsets'][test]['each'])[::-1][:8]) if label != "scanner" else "") for test in TESTS]
    text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    for name in ("out", "adni", "--homes", "--anchors", "--manifest", "--freesurfer", "--measure-names"):
        s.add_argument(name, **({"required": True} if name.startswith("--") else {}))
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("out")
    r.add_argument("--homes", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        import groups361  # as a module: the worker processes look its functions up by name

        groups361.score(a.out, a)
    else:
        rules(a.out, a.homes, a.summary)


if __name__ == "__main__":
    main()
