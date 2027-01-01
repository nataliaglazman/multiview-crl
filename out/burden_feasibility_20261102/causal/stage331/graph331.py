"""Stage 331 (rules in NOTES.md, written before this code): on real scans, which learned code gives the better causal graph?

Seven brain measures are read from a code with stage 304's people, folds and reader. simulate_tabular adds a table whose causes are known, driven by the measured
values. PC draws the graph among the measures as read and the table, in the people no network trained on. Scored: the brain-to-table links. Nothing is trained.
Group results only: no subject ID, no per-person value.

  python graph331.py list
  python graph331.py part OUT.npz --how both|T1|FLAIR --code R|A|E|X|true|W|Wraw|P|Praw|image <input flags>       # cluster
  python graph331.py join OUT.json --parts DIR --saved304 FILE --saved323 DIR                                    # cluster
  python graph331.py rule OUT.json [--again JSON] [--text TXT]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import pc331 as P

NODES = {"grey matter": "ST154SV", "ventricle": "ST37SV", "lesion load": "ST128SV", "hippocampus": "ST29SV", "entorhinal thickness": "ST24TA", "thalamus": "ST61SV",
         "frontal area": "ST56SA"}
# the 200 other picks take one measure from each of these lists; "TA" and "SA" stand for every cortical region's thickness and area
KINDS = (("ST154SV", "ST149SV", "ST152SV", "ST155SV"), ("ST37SV", "ST96SV"), ("ST128SV",), ("ST29SV", "ST88SV"), "TA",
         ("ST61SV", "ST120SV", "ST16SV", "ST75SV", "ST53SV", "ST112SV", "ST42SV", "ST101SV", "ST11SV", "ST70SV", "ST12SV", "ST71SV"), "SA")
NOT_CORTEX = ("ST28SA",)  # the area of the left hemisphere's white matter
CODES = {"A": "autoencoder", "R": "contrastive", "E": "regions", "true": "measured values", "X": "useless code", "W": "plain, whole", "Wraw": "plain, whole, equal sizes",
         "P": "plain, regions", "Praw": "plain, regions, equal sizes", "image": "plain, 64 patterns"}
HOWS = ("both", "T1", "FLAIR")
PARTS = sorted(((h, c) for h in HOWS for c in CODES if h == "both" or c not in ("true", "X")), key=lambda x: x[1] not in "AREX")  # three seeds first
STUDIES, SUBSETS, KEEP = 400, 400, 0.8
PICKS, PICK_STUDIES = 200, 100
LINE = 0.05
TOL, READABLE, FLOOR = 0.002, 0.80, 0.10  # gates 2, 3 and 4
PAIRS = {"A": ("R", "A"), "B": ("E", "R")}  # the first code's score minus the second's
FLAGS = ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs")  # stage 304's


def pool(names):
    """The measures to choose from, kind by kind."""
    return [[x for x in names if x.endswith(k) and x not in NOT_CORTEX] if isinstance(k, str) else list(k) for k in KINDS]


def picks(names):
    r = np.random.default_rng(331)
    return [[str(r.choice(k)) for k in pool(names)] for _ in range(PICKS)]


def load(a):
    """{label: (people, columns)} over the bank's people in order, and their IDs (training, held out)."""
    if a.code in ("R", "E", "true"):
        import both304 as B
        import why318 as W

        reps, ids, labels = W.load(argparse.Namespace(**{**vars(a), "code": "E" if a.code == "E" else "R"}))
        return {x: B.block(reps[x], a.how) for x in labels}, ids
    import codes323 as Q

    return Q.load(a)


def read(x, m):
    """Each measure (columns of m) read from the code x in stage 304's folds, by its reader."""
    import bias304 as F
    import code_to_code as T
    import core281 as C

    return C.cross_predict(x, m, T.fold_list(len(m)), F.reader)[1]["kernel"]


def measured(a, ids):
    """Stage 304's table: the measures' names, each one's values (scaled), the people's rows in the bank, and which of them are held out."""
    import both304 as B

    names, rows, y, _, _ = B.table("whole", ids, a)
    use = sorted({x for k in pool(names) for x in k} | set(NODES.values()), key=names.index)
    m = y[:, [names.index(x) for x in use]]
    return use, (m - m.mean(0)) / m.std(0), rows, rows >= len(ids[0])


def part_cmd(a):
    import adni_anchors as AA

    t0 = time.time()
    codes, ids = load(a)
    names, m, rows, held = measured(a, ids)
    if a.code == "true":
        reads = {"true": m}
    else:
        order = np.random.default_rng(323).permutation(len(rows)) if a.code == "X" else np.arange(len(rows))
        reads = {x: read(c[rows][order], m) for x, c in codes.items()}
    t1, n = time.time(), int(held.sum())
    at = [names.index(x) for x in NODES.values()]
    z, truth = P.draw(m[:, at], held, range(STUDIES))
    who, w = P.parents(truth), P.subsets(n, round(KEEP * n), SUBSETS)
    other = []
    for i, pick in enumerate(picks(names)):
        k = [names.index(x) for x in pick]
        other.append((k, *P.draw(m[:, k], held, range(10000 + i * PICK_STUDIES, 10000 + (i + 1) * PICK_STUDIES))))
    out = {k: [] for k in ("score", "known", "table", "hits", "false", "study", "linked", "picks", "r2")}
    for p in reads.values():
        x = p[held]
        full = P.links_of(np.ones((1, n)), x[:, at], z)
        every = [P.f1(full, truth)] + [P.f1(P.links_of(w[i : i + 10], x[:, at], z), truth) for i in range(0, SUBSETS, 10)]
        for name, g in (("score", "brain-table"), ("known", "known"), ("table", "table")):
            out[name].append(np.concatenate([e[g][0].mean(1) for e in every]))
        out["hits"].append(every[0]["brain-table"][1].mean()), out["false"].append(every[0]["brain-table"][2].mean())
        out["study"].append(every[0]["brain-table"][0][0])
        out["linked"].append([[full[0][who[:, r] == q, : P.SEVEN, P.SEVEN + 3 + r].sum(0) for q in range(P.SEVEN)] for r in (0, 1)])  # role, true cause, measure linked
        out["picks"].append([P.f1(P.links_of(np.ones((1, n)), x[:, k], z2), t2)["brain-table"][0].mean() for k, z2, t2 in other])
        out["r2"].append(AA.r2(m[held], x))
    np.savez(a.out, how=a.how, code=a.code, labels=list(reads), names=names, people=[len(rows), n], drawn=[np.bincount(who[:, r], minlength=P.SEVEN) for r in (0, 1)],
             corr=np.corrcoef(m[:, at].T), **{k: np.array(v) for k, v in out.items()})
    print(f"PART {a.how} {a.code}: {len(reads)} codes, {len(names)} measures read, {len(rows)} people, {n} held out; reading {t1 - t0:.0f} s, graphs {time.time() - t1:.0f} s", flush=True)


# --- the numbers and the rules --------------------------------------------------------------------------------------------


def ends(rows):
    """A score for everyone (first) and in the subsets: [score, low, high]. Leaving out one fifth of the people needs the factor 2."""
    half = 1.96 * np.sqrt(KEEP / (1 - KEEP)) * np.std(rows[1:])
    return [float(rows[0]), float(rows[0] - half), float(rows[0] + half)]


def word(gap, pairs):
    if gap[0] >= LINE and gap[1] > 0 and min(pairs) > 0:
        return "better graph"
    return "worse graph" if gap[0] <= -LINE and gap[2] < 0 and max(pairs) < 0 else "no clear difference"


def versus(a, b):
    """a and b: (seeds, 1 + subsets). The first code's average score minus the second's."""
    gap, pairs = ends(a.mean(0) - b.mean(0)), (a[:, None, 0] - b[None, :, 0]).ravel().tolist()
    return {"gap": gap, "pairs": pairs, "word": word(gap, pairs)}


def join(a):
    parts = {}
    for h, c in PARTS:
        with np.load(Path(a.parts) / f"{h}_{c}.npz") as d:
            parts[h, c] = {k: d[k] for k in d.files}
    first = parts["both", "true"]
    names = [str(x) for x in first["names"]]
    for p in parts.values():
        assert [str(x) for x in p["names"]] == names and p["people"].tolist() == first["people"].tolist() and np.array_equal(p["drawn"], first["drawn"])
        assert p["score"].shape[1] == SUBSETS + 1 and np.isfinite(p["score"]).all()
    at = [names.index(x) for x in NODES.values()]
    # one scan: T1 and FLAIR scored apart, then averaged
    one = lambda c, k: (parts["T1", c][k] + parts["FLAIR", c][k]) / 2
    get = lambda h, c, k: one(c, k) if h == "one" else parts[h, c][k]
    out = {"people": first["people"].tolist(), "studies": STUDIES, "subsets": SUBSETS, "nodes": NODES, "corr": first["corr"].tolist(), "drawn": first["drawn"].tolist(), "codes": {}, "verdicts": {}}
    for h in ("both", "one", "T1", "FLAIR"):
        out["codes"][h] = {}
        for c in CODES if h == "both" else [c for c in CODES if c not in ("true", "X")]:
            linked, drawn = get(h, c, "linked").mean(0), first["drawn"]
            out["codes"][h][c] = {"name": CODES[c], "score": ends(get(h, c, "score").mean(0)), "seeds": get(h, c, "score")[:, 0].tolist(), "known links": ends(get(h, c, "known").mean(0)),
                                  "table links": float(get(h, c, "table")[:, 0].mean()), "found of 2": float(get(h, c, "hits").mean()), "false": float(get(h, c, "false").mean()),
                                  "read": dict(zip(NODES, get(h, c, "r2")[:, at].mean(0).tolist())),
                                  "link found": {n: float(sum(linked[r][q][q] for r in (0, 1)) / drawn[:, q].sum()) for q, n in enumerate(NODES)},
                                  "linked": (linked.sum(0) / drawn.sum(0)[:, None]).tolist()}  # a row: this measure is the cause; its share of studies with a link to each measure
        out["verdicts"][h] = {k: versus(get(h, x, "score"), get(h, y, "score")) for k, (x, y) in PAIRS.items()}
        for k, (x, y) in PAIRS.items():
            d = get(h, x, "picks").mean(0) - get(h, y, "picks").mean(0)
            out["verdicts"][h][k]["picks"] = {"mean": float(d.mean()), "low": float(np.percentile(d, 5)), "high": float(np.percentile(d, 95)), "ahead": float((d > 0).mean()), "over the line": float((d >= LINE).mean()),
                                              "behind by the line": float((d <= -LINE).mean()), "scores": [float(get(h, q, "picks").mean()) for q in (x, y)]}
    # what the second script and the check on the PC need: every seed's score for everyone and in the subsets
    out["rows"], out["study"] = ({c: np.round(parts["both", c][k], 12).tolist() for c in ("R", "A", "E", "true", "X")} for k in ("score", "study"))
    saved, miss = json.loads(Path(a.saved304).read_text())["whole"], {}
    for h in HOWS:
        for c in "RA":
            old = np.array(saved[h][f"{c}_seeds"])[:, [saved["names"].index(x) for x in names]]
            gap = np.abs(parts[h, c]["r2"] - old)
            miss[f"{h} {c}"] = [float(gap[:, at].max()), float(gap.max())]
    for c in "RE":  # the regions' saved reads, for those of the measures that stage 323 used (its 84)
        gaps = []
        for path in sorted(Path(a.saved323).glob(f"best_both_{c}_0_*of*.npz")):
            with np.load(path) as d:
                for j, x in enumerate(d["names"].astype(str)):
                    if x in names:
                        gaps.append((x in NODES.values(), float(np.abs(1 - d["unread"][:, 0, j] - parts["both", c]["r2"][:, names.index(x)]).max())))
        miss[f"both {c}, stage 323"] = [max([g for q, g in gaps if q], default=None), max([g for _, g in gaps], default=None), sum(q for q, _ in gaps), len(gaps)]
    out["reads repeat"] = miss
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", len(parts), "parts; reads repeat within", max(v[0] for v in miss.values() if v[0] is not None), flush=True)


def rule(path, again=None, out=None):
    d = json.loads(Path(path).read_text())
    s, g3 = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]", lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    both, miss = d["codes"]["both"], max(v[0] for v in d["reads repeat"].values() if v[0] is not None)
    second = json.loads(Path(again).read_text()) if again else None
    gates = [(f"2. reads repeat the saved ones within {miss:.1e}, {d['people'][0]} people, {d['people'][1]} held out", miss <= TOL),
             (f"3. measured values score {both['true']['score'][0]:.3f} (at least {READABLE})", both["true"]["score"][0] >= READABLE),
             (f"4. useless code scores {both['X']['score'][0]:.3f} (at most {FLOOR})", both["X"]["score"][0] <= FLOOR)]
    if second:
        gates.append((f"5. causal-learn, one graph at a time: {second['graphs']} graphs, {second['differ']} differ, scores within {second['gap']:.1e}", second["gap"] <= 1e-9))
    lines = ["GATES (gate 1 is in sim331.txt)"] + [f"  {t}: {'passes' if ok else 'FAILS'}" for t, ok in gates]
    if not all(ok for _, ok in gates):
        lines.append("A GATE FAILS: NOTHING IS READ")
    else:
        names = {"A": "Rule A, contrastive minus autoencoder", "B": "Rule B, regions minus contrastive"}
        for h, title in (("both", "THE VERDICTS, both scans side by side"), ("one", "Described: one scan (T1 and FLAIR averaged)"), ("T1", "  T1 alone"), ("FLAIR", "  FLAIR alone")):
            lines.append("\n" + title)
            for k, v in d["verdicts"][h].items():
                lines.append(f"  {names[k]}: {g3(v['gap'])}; seed pairs {min(v['pairs']):+.3f} to {max(v['pairs']):+.3f}: {v['word'].upper() if h == 'both' else v['word']}")
        for h, title in (("both", "SCORES, both scans"), ("one", "Scores, one scan")):
            lines.append("\n" + title + ": brain-to-table links (seeds) | links found of 2, false links | all known links")
            for c, v in d["codes"][h].items():
                lines.append(f"  {v['name']:28s} {s(v['score'])} ({', '.join(f'{x:.3f}' for x in v['seeds'])}) | {v['found of 2']:.2f}, {v['false']:.2f} | {s(v['known links'])}")
        for h in ("both", "one"):
            lines.append(f"\nWhose link is found, {h if h == 'both' else 'one scan'}: " + " | ".join(NODES))
            for c, v in d["codes"][h].items():
                lines.append(f"  {v['name']:28s} " + " ".join(f"{x:.2f}" for x in v["link found"].values()) + "   read (R2) " + " ".join(f"{x:.2f}" for x in v["read"].values()))
        for h in ("both", "one"):
            for k, v in d["verdicts"][h].items():
                q = v["picks"]
                lines.append(f"{PICKS} other picks, {h if h == 'both' else 'one scan'}, {names[k][8:]}: {q['mean']:+.3f} on average (5% to 95%: {q['low']:+.3f} to {q['high']:+.3f}), ahead in {q['ahead']:.0%}, by {LINE} or more in {q['over the line']:.0%}, behind by that in {q['behind by the line']:.0%}")
        far = np.array(d["corr"])
        i, j = np.unravel_index(np.abs(far - np.eye(P.SEVEN)).argmax(), far.shape)
        lines.append(f"Most alike of the seven measured values: {list(NODES)[i]} and {list(NODES)[j]}, r = {far[i, j]:.2f}")
    text = "\n".join(lines)
    print(text, flush=True)
    if out:
        Path(out).write_text(text + "\n")
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("list", "part", "join", "rule"))
    p.add_argument("out", nargs="?")
    p.add_argument("--how", choices=HOWS)
    p.add_argument("--code", choices=tuple(CODES))
    for f in ("--parts", "--saved304", "--saved323", "--again", "--text", *FLAGS):
        p.add_argument(f)
    a = p.parse_args()
    if a.command == "list":
        print("\n".join(" ".join(x) for x in PARTS))
    elif a.command == "rule":
        rule(a.out, a.again, a.text)
    else:
        {"part": part_cmd, "join": join}[a.command](a)


if __name__ == "__main__":
    main()
