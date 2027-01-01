"""Stage 363 (rules: NOTES.md): is the scanner why p-tau217's place gets unclear in stage 361? No training.

    python scanner363.py score OUT.json ADNI --homes JSON --anchors CSV --manifest CSV --freesurfer CSV --measure-names JSON [--jobs 16]
    python scanner363.py rules OUT.json [--summary rules.txt]

1. Measures and lobes whose region is known, as hard to place as p-tau217, before and after the same adjustment for site and scan settings.
2. The part of p-tau217 that goes with site and scan settings: what it names by itself, and beside a signal seen all over the brain.
3. p-tau217 with noise added until the regions explain as little of it as after the adjustment, with shuffled labels adjusted for.
OUT.json holds named regions, shares and counts over people, nothing per person.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import graph320 as G
import graph322 as N
import groups361 as Q

SEEDS, REGIONS, K, PLACE = G.SEEDS, G.REGIONS, G.K, Q.PLACE
MARKER, TEST = "ptau217", "sensitive"  # the version stage 361 reads p-tau217 with
COPIES = {"measures": 10, "lobes": 100}  # draws of the noise for each outcome
DRAWS, WIDE = 1000, 5  # draws of tests 2 and 3; directions in the signal seen all over the brain
USUAL, RARE = 0.10, 0.05
GOOD, BAD = {"measures": 0.80, "lobes": 0.20}, {"measures": 0.60, "lobes": 0.10}  # a right region held; regions right above random ones
FEW = 30


class Fit:
    """The codes of all runs, and outcomes, with z taken out."""

    def __init__(self, runs, z):
        u, s, _ = np.linalg.svd(np.column_stack([np.ones(len(z)), z]), full_matrices=False)
        self.known = u[:, s > 1e-8 * s[0]]
        self.free = len(z) - self.known.shape[1]
        self.codes = [self.clean(x) for x in runs]
        self.spans = [np.linalg.qr(x)[0] for x in self.codes]

    def clean(self, v):
        v = v - self.known @ (self.known.T @ v)
        return v / np.linalg.norm(v, axis=0)

    def adjusted(self, raw):
        return 1 - (1 - raw) * self.free / (self.free - REGIONS * K)

    def share(self, y):
        """How much of each outcome all regions explain, adjusted for the number of columns: the middle run."""
        y = self.clean(y)
        return np.median([self.adjusted(((q.T @ y) ** 2).sum(0)) for q in self.spans], 0)

    def weaker(self, y, draw, part):
        """One outcome with noise from ``draw`` mixed in until share() is exactly ``part``. None if it is less than that to begin with."""
        y = self.clean(y)
        if self.share(y[:, None])[0] < part:
            return None
        while True:
            noise = self.clean(draw())
            noise = noise - (noise @ y) * y
            noise /= np.linalg.norm(noise)
            two = np.column_stack([y, noise])
            grams = [(q.T @ two).T @ (q.T @ two) for q in self.spans]

            def over(t):
                w = np.array([np.cos(t), np.sin(t)])
                return np.median([self.adjusted(w @ g @ w) for g in grams]) - part  # noqa: B023

            if over(np.pi / 2) < 0:  # else this noise by itself has more: another draw
                break
        t = brentq(over, 0, np.pi / 2, xtol=1e-13)
        return np.cos(t) * y + np.sin(t) * noise


def groups(runs, y, z):
    return Q.groups(runs, y, z, K, TEST)[0]


def known_places(runs, clean, asks, z, wide, part):
    """asks: (key, outcome, copy) of each weakened outcome. Its group and share before and after ``wide`` is adjusted for in place of z."""
    fit, kept, made = Fit(runs, z), [], []
    for key, j, c in asks:
        rng = np.random.default_rng([363, 1, key, j, c])
        v = fit.weaker(clean[:, j], lambda: rng.standard_normal(len(z)), part)  # noqa: B023
        if v is not None:
            kept.append(j)
            made.append(v)
    if not kept:
        return []
    made = np.column_stack(made)
    off = float(np.abs(fit.share(made) - part).max())
    return list(zip(kept, groups(runs, made, z), groups(runs, made, wide), Fit(runs, wide).share(made).round(4).tolist(), [off] * len(kept)))


def seen_everywhere(fit):
    """The directions that single regions, in all runs, explain most of on average, and that average share."""
    blocks = [np.linalg.qr(x[:, r * K : (r + 1) * K])[0] for x in fit.codes for r in range(REGIONS)]
    u, s, _ = np.linalg.svd(np.hstack(blocks), full_matrices=False)
    return u[:, :WIDE], s[:WIDE] ** 2 / len(blocks)


def split(y, z, fit):
    """y without z, cut into what goes with the labels in ``fit`` and the rest."""
    y = G.residual(y[:, None], z)[0][:, 0]
    rest = y - fit.known @ (fit.known.T @ y)
    return y - rest, rest


def site_part(runs, y, z, wide, everywhere, part, draws):
    """The part of y that goes with site and scan settings, with the rest of y (1) shuffled among people, (2) replaced by a signal seen all
    over the brain, as strong as what the regions explain of the real rest; (3) as 2, but the site part is shuffled too."""
    fit, made = Fit(runs, wide), []
    site, rest = split(y, z, fit)
    for i in draws:
        rng = np.random.default_rng([363, 2, i])
        wave = fit.weaker(everywhere @ rng.standard_normal(WIDE), lambda: rest[rng.permutation(len(y))], part) * np.linalg.norm(rest)  # noqa: B023
        made += [site + rest[rng.permutation(len(y))], site + wave, site[rng.permutation(len(y))] + wave]
    made = np.column_stack(made)
    return list(zip(groups(runs, made, z), Fit(runs, z).share(made).round(4).tolist()))


def fainter(runs, y, z, labels, part, draws):
    """y as faint as after the adjustment, but the labels are shuffled among people: as many things adjusted for, nothing about the scanner."""
    out = []
    for i in draws:
        rng = np.random.default_rng([363, 3, i])
        with_shuffled = np.column_stack([z, labels[rng.permutation(len(y))]])
        v = Fit(runs, with_shuffled).weaker(y, lambda: rng.standard_normal(len(y)), part)  # noqa: B023
        if v is not None:
            out += groups(runs, v[:, None], with_shuffled)
    return out


def lead(runs, y, z, place):
    """Among all sets of as many regions as the place has: where the place stands by how much of y a set explains (1 = most), and the best set."""
    sets, by_run = list(itertools.combinations(range(REGIONS), len(place))), []
    y = G.residual(y[:, None], z)[0][:, 0]
    for x in runs:
        x, _ = G.residual(x, z)
        gram, with_y = x.T @ x, x.T @ y
        ix = np.array([[c for r in s for c in range(r * K, (r + 1) * K)] for s in sets])
        b = with_y[ix][:, :, None]
        by_run.append((b * np.linalg.solve(gram[ix[:, :, None], ix[:, None, :]], b)).sum((1, 2)))
    explains = np.median(by_run, 0)
    mine = explains[sets.index(tuple(place))]
    return {"place": int((explains > mine).sum()) + 1, "of": len(sets), "best": list(sets[int(explains.argmax())]), "place explains": round(float(mine), 4), "best explains": round(float(explains.max()), 4)}


def score(out, a):
    import adni_audit as AU
    import name_content as NC
    import score263 as S263
    from joblib import Parallel, delayed

    t0, adni, homes = time.time(), Path(a.adni), json.loads(Path(a.homes).read_text())
    p = N.cohort(a)
    old, bank, j = p.old, adni / "bank_n4_96", list(N.MARKERS).index(MARKER)
    use = np.isfinite(p.markers[:, j])
    facts = {"known places": len(old.rows), MARKER: int(use.sum()), "in both": int(use[p.same].sum())}
    print(f"PEOPLE {facts} ({time.time() - t0:.0f} s)", flush=True)
    codes = [G.cut(S263.load_code(adni / G.CODES["R"][0].format(s), bank), K, len(np.load(bank / "train_ids.npy", allow_pickle=True)))[0] for s in SEEDS]

    # the outcomes whose region is known, as in stage 361
    before, words = json.loads((adni / "stage317" / "score.json").read_text()), json.loads(Path(a.measure_names).read_text())
    asked = [before["names"][i] for i in before["tables"]["whole"]["readable"]]
    readable = [(old.names.index(c), words[c], words[c].split(" ")[0]) for c in asked if c in old.names]
    readable = [(i, name, s) for i, name, s in readable if s in homes["structures"]]
    names = [name for _, name, _ in readable]
    right = np.array([homes["structures"][s]["share"] for _, _, s in readable]) >= G.RIGHT
    wrong = ~right & (np.array([homes["structures"][s]["within_10mm"] for _, _, s in readable]) < G.NEAR)
    lobes = Q.lobe_members(names)
    clean = {"measures": G.residual(old.measures[:, [i for i, _, _ in readable]], old.z)[0]}
    clean["lobes"] = G.residual(np.column_stack([clean["measures"][:, js].sum(1) for js in lobes.values()]), old.z)[0]

    # p-tau217 before and after the adjustment: stage 361 again
    y, z, runs = N.normal_scores(p.markers[use, j]), p.z[use], [x[0][p.rows[use]] for x in codes]
    info, ids = AU.subjects(a.manifest, a.anchors)[0], np.concatenate([np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in G.SPLITS])
    labels = AU.label_codes(info, ids[p.rows])
    blocks = {k: AU.one_hot(*labels[k])[use] for k in NC.ACQUISITION}
    if not np.array_equal(np.concatenate(list(blocks.values()), 1), p.protocol[use]):
        raise SystemExit("the labels differ from stage 322's")
    settings = [k for k in blocks if k != "site"]
    adjust = {"before": z, "after": np.column_stack([z, p.protocol[use]]), "site": np.column_stack([z, blocks["site"]]), "settings": np.column_stack([z, *(blocks[k] for k in settings)])}
    marker = {}
    for name, q in adjust.items():
        fit = Fit(runs, q)
        marker[name] = {"group": groups(runs, y[:, None], q)[0], "share": round(float(fit.share(y[:, None])[0]), 4), "adjusted for": fit.known.shape[1] - 1}
        if name != "before":  # how much of p-tau217 the labels explain by themselves
            extra, left = fit.known.shape[1] - z.shape[1] - 1, len(y) - 1 - z.shape[1]
            marker[name]["labels explain"] = round(float(1 - (split(y, z, fit)[1] ** 2).sum() * left / (left - extra)), 4)
    ref = adni / "stage361" / "score.json"
    if ref.exists():
        then = json.loads(ref.read_text())["markers"][MARKER]
        same = all(marker[ours]["group"] == then[theirs][TEST]["group"] and abs(marker[ours]["share"] - then[theirs]["all"]) < 1e-9 for ours, theirs in (("before", "T1"), ("after", "scanner")))
        print(f"GATE stage 361's regions and shares for {MARKER} before and after the adjustment again: {same}", flush=True)
        if not same:
            raise SystemExit(f"stage 361 is not reproduced: {marker}")
    place, whole, rest = marker["before"]["group"], marker["before"]["share"], max(marker["after"]["share"], 0.02)
    if not place:
        raise SystemExit("no place to ask about")
    evidence = len(y) * whole / (1 - whole)
    parts = {"as hard": evidence / (evidence + len(old.rows)), "as faint": whole}

    todo, main = [], [x[0][old.rows] for x in codes]
    wide = np.column_stack([old.z, p.protocol[p.same]])  # the very columns that p-tau217 is adjusted for
    for how, part in parts.items():
        for key, (kind, copies) in enumerate(COPIES.items()):
            asks = [(key, i, c) for i in range(clean[kind].shape[1]) for c in range(copies)]
            todo.extend((("known", how, kind), known_places, (main, clean[kind], asks[i : i + 20], old.z, wide, part)) for i in range(0, len(asks), 20))
    after = Fit(runs, adjust["after"])
    everywhere, held = seen_everywhere(after)
    todo.extend((("site part",), site_part, (runs, y, z, adjust["after"], everywhere, rest, range(i, i + 10))) for i in range(0, DRAWS, 10))
    todo.extend((("fainter",), fainter, (runs, y, z, p.protocol[use], rest, range(i, i + 10))) for i in range(0, DRAWS, 10))
    some = N.subsets(len(y), 361, j)  # stage 361's 80% subsets
    todo.extend((("subsets", name), Q.groups, (runs, y[:, None], adjust[name], K, TEST, some[i : i + 5])) for name in ("before", "after") for i in range(0, len(some), 5))
    got = {}
    for (key, _, _), res in zip(todo, Parallel(n_jobs=a.jobs, backend="loky")(delayed(f)(*args) for _, f, args in todo)):
        got.setdefault(key, []).extend(res[0] if key[0] == "subsets" else res)
    print(f"GROUPS {sum(len(v) for v in got.values())} ({time.time() - t0:.0f} s)", flush=True)

    off = max(r[4] for key, v in got.items() if key[0] == "known" for r in v)
    print(f"TEST the weakened outcomes have the wanted share to {off:.1e}", flush=True)
    if off > 1e-9:
        raise SystemExit("the shares are off")
    report = {"people": facts, "marker": marker, "measures": names, "right": right.astype(int).tolist(), "wrong": wrong.astype(int).tolist(), "lobes": lobes, "known": {}, "known adjusted for": Fit(main, wide).known.shape[1] - 1}
    for how, part in parts.items():
        report["known"][how] = {"part": round(part, 4), **{kind: {"of": [r[0] for r in v], "before": [r[1] for r in v], "after": [r[2] for r in v], "share after": [r[3] for r in v]} for kind in COPIES for v in [got["known", how, kind]]}}
    worlds = ("alone", "beside", "beside, shuffled")
    report["site part"] = {name: {"groups": [g for g, _ in got["site part",][i::3]], "share": round(float(np.mean([s for _, s in got["site part",][i::3]])), 4)} for i, name in enumerate(worlds)}
    report["site part"]["one region explains of the signal seen everywhere"] = held.round(3).tolist()
    report["fainter"] = {"part": rest, "groups": got["fainter",]}
    site, _ = split(y, z, after)
    report["lead"] = {"before": lead(runs, y, z, place), "after": lead(runs, y, adjust["after"], place), "site part": lead(runs, site, z, place)}
    report["subsets"] = {name: got["subsets", name] for name in ("before", "after")}
    new = Path(f"{out}.new")
    new.write_text(json.dumps(report) + "\n")
    new.replace(out)
    print(f"SCORE {out} ({time.time() - t0:.0f} s)", flush=True)


# --- the rules -----------------------------------------------------------------------------------------------------------------


def verdicts(sc):
    right, wrong = (np.array(sc[k], dtype=bool) for k in ("right", "wrong"))
    lobe = np.array([right[js].any(0) for js in sc["lobes"].values()])
    key = {"measures": (right, wrong), "lobes": (lobe, ~lobe & np.array([wrong[js].all(0) for js in sc["lobes"].values()]))}
    place = set(sc["marker"]["before"]["group"])
    small = lambda g: 0 < len(g) <= PLACE  # noqa: E731
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")  # noqa: E731
    like = lambda g: small(g) and len(place & set(g)) / len(place | set(g)) >= 0.5  # noqa: E731, stage 361's "same place"
    out = {"known": {}}
    drop = 1 - sc["marker"]["after"]["share"] / sc["marker"]["before"]["share"]
    for how, m in sc["known"].items():
        rows = {kind: [r for r in zip(m[kind]["of"], m[kind]["before"], m[kind]["after"]) if r[1] and abs(len(r[1]) - len(place)) <= 1] for kind in COPIES}
        lost = {kind: [r for r in v if not small(r[2])] for kind, v in rows.items()}
        kept = {kind: [r for r in v if small(r[2])] for kind, v in rows.items()}
        judge = lambda kind, v: Q.quality([r[1] for r in v], *(k[[r[0] for r in v]] if v else k[:0] for k in key[kind]), PLACE)  # noqa: E731, B023
        drops = [1 - s / m["part"] for kind in COPIES for s in m[kind]["share after"]]
        out["known"][how] = {"like it": {k: len(v) for k, v in rows.items()}, "lost": {k: len(v) for k, v in lost.items()}, "share lost": sum(map(len, lost.values())) / max(sum(map(len, rows.values())), 1),
                             "first group, lost": {k: judge(k, v) for k, v in lost.items()}, "first group, kept": {k: judge(k, v) for k, v in kept.items()},
                             "after, lost": {k: float(np.mean([key[k][0][r[0], r[2]].any() for r in v])) if v else float("nan") for k, v in lost.items()},
                             "drop": float(np.median(drops)), "drops as much": mean([d >= drop for d in drops])}
    one = out["known"]["as hard"]
    level = {"measures": one["first group, lost"]["measures"]["right one"], "lobes": one["first group, lost"]["lobes"]["regions right"] - one["first group, lost"]["lobes"]["regions by chance"]}
    enough = [k for k in COPIES if one["lost"][k] >= FEW]
    out["still right"] = "too few to tell" if not enough else "no" if any(level[k] < BAD[k] for k in enough) else "yes" if all(level[k] >= GOOD[k] for k in enough) else "unclear"
    out["level"], out["judged on"] = level, enough
    made = {name: mean([like(g) for g in sc["site part"][name]["groups"]]) for name in ("alone", "beside", "beside, shuffled")}
    out["made by site"] = {**made, "any place": mean([small(g) for g in sc["site part"]["alone"]["groups"]]), "word": "yes" if made["alone"] > RARE or (made["beside"] > RARE and made["beside"] - made["beside, shuffled"] >= RARE) else "no"}
    out["fainter"] = mean([not small(g) for g in sc["fainter"]["groups"]])
    usual, enough_alone = one["share lost"], out["fainter"]
    if small(sc["marker"]["after"]["group"]):
        out["word"] = "the place is not lost"
    elif out["made by site"]["word"] == "yes" or out["still right"] == "no" or max(usual, enough_alone) < RARE:
        out["word"] = "the scanner could be why"
    elif out["still right"] == "yes" and max(usual, enough_alone) >= USUAL:
        out["word"] = "not the scanner"
    else:
        out["word"] = "can't say"
    out["drop"], out["more than usual"] = drop, bool(one["drops as much"] <= RARE)
    return out


def rules(path, summary=None):
    sc = json.loads(Path(path).read_text())
    v, say = verdicts(sc), lambda g: "nothing" if not g else f"{len(g)}: " + ", ".join(f"g{r:02d}" for r in g)  # noqa: E731
    lines = ["== Stage 363: is the scanner why p-tau217's place gets unclear?", f"people: {sc['people']}",
             f"THE WORD: {v['word'].upper()}" + ("; part of the link goes with site or scan settings, more than for brain measures" if v["more than usual"] else "")]
    one, s, m = v["known"]["as hard"], v["made by site"], sc["marker"]
    lines.append(f"1. known places as hard as p-tau217 ({sc['known']['as hard']['part']:.1%} explained): of {sum(one['like it'].values())} with a first group like its own, {one['share lost']:.1%} lose their place after the adjustment "
                 f"({'usual' if one['share lost'] >= USUAL else 'rare' if one['share lost'] < RARE else 'neither usual nor rare'}); was the first group right in those? {v['still right'].upper()} (judged on {', '.join(v['judged on']) or 'neither'}); {sc['known adjusted for']} things adjusted for")
    lines.append(f"2. can site and scan settings make this place? {s['word'].upper()}: by themselves in {s['alone']:.1%} of {len(sc['site part']['alone']['groups'])} tries (any place in {s['any place']:.1%}); "
                 f"beside a signal seen all over the brain {s['beside']:.1%}, with the site part shuffled {s['beside, shuffled']:.1%}")
    lines.append(f"3. is less to go on enough? p-tau217 made as faint as after the adjustment ({sc['fainter']['part']:.1%}), scanner untouched: place lost in {v['fainter']:.1%} of {len(sc['fainter']['groups'])} tries "
                 f"({'enough' if v['fainter'] >= USUAL else 'not enough' if v['fainter'] < RARE else 'neither'})")
    lines.append(f"p-tau217 loses {v['drop']:.0%} of what the regions explain; known places lose {one['drop']:.0%} (the middle one), as much as p-tau217 in {one['drops as much']:.1%}")
    for name, g in m.items():
        lines.append(f"   {name:9s} {g['adjusted for']:3d} things adjusted for, regions explain {g['share']:.1%}" + (f", labels alone {g['labels explain']:.1%}" if "labels explain" in g else "") + f"; group {say(g['group'])}")
    for name, r in sc["lead"].items():
        lines.append(f"   {name:9s} the place is number {r['place']} of {r['of']} sets of as many regions (explains {r['place explains']:.3f}); the best is {say(r['best'])} ({r['best explains']:.3f})")
    for how, k in v["known"].items():
        lines.append(f"-- {how}: {sc['known'][how]['part']:.1%} explained; lose {k['drop']:.0%} (the middle one), as much as p-tau217 in {k['drops as much']:.1%}; place lost in {k['share lost']:.1%}")
        for kind in COPIES:
            b, c = k["first group, lost"][kind], k["first group, kept"][kind]
            lines.append(f"   {kind:8s} like p-tau217 {k['like it'][kind]:4d}, lost {k['lost'][kind]:3d} ({k['lost'][kind] / max(k['like it'][kind], 1):.1%}) | first group holds a right region: lost {b['right one']:.2f} (random {b['by chance']:.2f}), kept {c['right one']:.2f} ({c['by chance']:.2f}) | "
                         f"only wrong: {b['only wrong']:.2f}, {c['only wrong']:.2f} | its regions right: lost {b['regions right']:.2f} ({b['regions by chance']:.2f}), kept {c['regions right']:.2f} ({c['regions by chance']:.2f}) | the wide group still holds a right one {k['after, lost'][kind]:.2f}")
    sizes = lambda gs: "/".join(f"{np.mean([lo <= len(g) <= hi for g in gs]):.2f}" for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 8), (9, 16)))  # noqa: E731
    lines.append("sizes of the groups: none / 1-2 / 3-5 / 6-8 / over 8")
    lines += [f"   site part {name}: {sizes(sc['site part'][name]['groups'])}, regions explain {sc['site part'][name]['share']:.3f}" for name in ("alone", "beside", "beside, shuffled")]
    lines.append(f"   fainter: {sizes(sc['fainter']['groups'])}")
    for name, gs in sc["subsets"].items():
        each = np.array([np.isin(range(REGIONS), g) for g in gs]).mean(0)
        lines.append(f"   80% subsets {name}: {sizes(gs)}; regions " + ", ".join(f"g{r:02d} {each[r]:.2f}" for r in np.argsort(-each)[:10]))
    lines.append(f"one region explains of the signal seen everywhere: {sc['site part']['one region explains of the signal seen everywhere']}")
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
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "score":
        import scanner363  # as a module: the worker processes look its functions up by name

        scanner363.score(a.out, a)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    main()
