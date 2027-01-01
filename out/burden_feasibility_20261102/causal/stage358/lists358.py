"""Stage 358: does subtracting the other regions bring regional detail forward on ADNI? Nothing is trained. (Rules: NOTES.md, frozen 26 Dec 2026 before this file.)

    python lists358.py build ADNI MAP.npz                                                     # cluster: every region's lists, into ADNI/stage358/codes
    python lists358.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV     # cluster: a share of the reads
    python lists358.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV      # cluster: the rest, the report
    python lists358.py rules SCORE.json [--summary TXT]                                       # anywhere

A list = the pairs of directions in one region that agree most between T1 and FLAIR, found without labels. The lists hold one row per person and stay on the cluster; OUT.json holds
group results only. Every finished read is kept in ADNI/stage358/parts, so a pod that starts again goes on from there. Reused unchanged: the lists' functions (stage 342's
depth342.py), the reads (stage 317's Reader, which is stage 305's reader for joined codes), stage 305's summary, stage 187's FreeSurfer table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import depth342 as D
import plain317 as Q
import score305 as P

SEEDS, SPLITS, REGIONS = P.SEEDS, P.SPLITS, Q.REGIONS
BLOCK, COMPONENTS, PAIRS, MOST = 4, 100, 32, 64  # voxels a block, components a scan, pairs in a list, the most pairs kept
LISTS = {  # what is subtracted (None, or the predictor's components and whether it is another person's), and the region's components
    "O": (None, 100), "N": ((100, False), 100), "X": ((100, True), 100), "N50": ((50, False), 100), "N200": ((200, False), 100),
    "O_50": (None, 50), "N_50": ((100, False), 50), "O_200": (None, 200), "N_200": ((100, False), 200)}
LIST_NAMES = {"O": "ordinary list", "N": "new list", "X": "control list", "N50": "new list, predictor of 50 components", "N200": "new list, predictor of 200 components",
              "O_50": "ordinary list, region in 50 components", "N_50": "new list, region in 50 components", "O_200": "ordinary list, region in 200 components",
              "N_200": "new list, region in 200 components"}
WHOLE, TRAINED = P.RS, P.ER
NAMES = {
    WHOLE: "whole-brain code", TRAINED: "trained region codes (stage 305)", "P32": "plain components, 32 a region (stage 317)",
    "O": "ordinary list alone", "N": "new list alone",
    "CO": "whole-brain code + ordinary list", "CN": "whole-brain code + new list", "CX": "whole-brain code + control list (other people's scans)",
    "CO16": "whole-brain code + ordinary list, 16 pairs", "CN16": "whole-brain code + new list, 16 pairs",
    "CO64": "whole-brain code + ordinary list, 64 pairs", "CN64": "whole-brain code + new list, 64 pairs", "CON": "whole-brain code + both lists",
    **{f"C{k}": f"whole-brain code + {LIST_NAMES[k]}" for k in ("N50", "N200", "O_50", "N_50", "O_200", "N_200")},
    "CR": "whole-brain code + trained region codes", "CRO": "both codes + ordinary list", "CRN": "both codes + new list",
    "V": "with labels, all regions' voxels", "VL": "with labels, what is left of them"}
MAIN, WIDE = "CN-CO", "CRN-CRO"
DIFFS = (("CN", "CO"), ("CRN", "CRO"), ("CX", "CO"), ("O", "P32"), ("N", "O"), ("CO", WHOLE), ("CN", WHOLE), ("CR", WHOLE), ("CN", "CO64"), ("CON", "CO64"), ("CN16", "CO16"),
         ("CN64", "CO64"), ("CN50", "CO"), ("CN200", "CO"), ("CN_50", "CO_50"), ("CN_200", "CO_200"), ("CRO", "CR"), ("CRN", "CR"), (TRAINED, "O"), (TRAINED, WHOLE), ("VL", "V"))
GO, DROP, LOSS = 0.02, 0.01, -0.02
CONTROL, STAND_IN = 0.01, 0.02  # gates X and S
D.ALPHAS = np.logspace(-5, 4, 19)  # wider than depth342's, for the described ridges (`overlap`, `with_labels`, `in_measures`); the lists don't use it


# --- the lists (cluster) ---------------------------------------------------------------------------------------------


def cut(bank, view, ids, geo):
    """One scan type of every person, training people first: [each region's voxels], and the whole scan in blocks. Refuses other people or another shape (gate V)."""
    where = [np.flatnonzero(geo.ravel() == i) for i in range(REGIONS)]
    inside, blocks, every = [], [], np.concatenate(where)
    for s in SPLITS:
        if not np.array_equal(np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str), ids[s]):
            raise SystemExit(f"gate V: the {s} scans are not the codes' people in their order")
        scans = np.load(f"{bank}/{s}_{view}.npy", mmap_mode="r")
        if scans.shape != (len(ids[s]), *geo.shape):
            raise SystemExit(f"gate V: scans of {scans.shape}, a map of {geo.shape}")
        for i in range(0, len(scans), 64):
            x = np.asarray(scans[i : i + 64], dtype=np.float32)
            inside.append(x.reshape(len(x), -1)[:, every])
            blocks.append(in_blocks(x))
    return np.split(np.concatenate(inside), np.cumsum([len(w) for w in where])[:-1], axis=1), np.concatenate(blocks)


def in_blocks(x):
    a, b, c = (n // BLOCK for n in x.shape[1:])
    return x.reshape(len(x), a, BLOCK, b, BLOCK, c, BLOCK).mean((2, 4, 6)).reshape(len(x), -1)


def left_over(x, rest, n, k, others):
    """One region's voxels (the n training people first) minus what the k strongest components of the rest of the scan predict; `others`: of another person's (depth342's @wrong)."""
    a, b = rest[:n], rest[n:]
    if others:
        r = np.random.default_rng(5)
        a, b = a[r.permutation(len(a))], b[r.permutation(len(b))]
    w = D.components(a, b, k)
    return np.concatenate(D.leftover(x[:n], x[n:], *(v.astype(np.float64) for v in w)))


def pairs(x, n, k=COMPONENTS):
    """The MOST pairs that agree best between the two scans of a region in k components, fitted on the n training people, for everyone: (2, people, MOST; zeros where k
    is smaller), and each pair's agreement in the training people and in the others."""
    f = np.stack(D.shared([v[:n] for v in x], x, k, MOST))
    z = lambda part: (part - part.mean(1, keepdims=True)) / part.std(1, keepdims=True)
    return np.pad(f, ((0, 0), (0, 0), (0, MOST - f.shape[2]))), [np.prod(z(part), axis=0).mean(0) for part in (f[:, :n], f[:, n:])]


def overlap(code, n):
    """How much of a region's numbers the other regions' numbers predict in people nothing was fitted on: the mean R2 over a region's numbers and both scans, a region."""
    out = []
    size = code.shape[2] // REGIONS
    for i in range(REGIONS):
        mine, each = np.arange(size * i, size * (i + 1)), []
        for x in code:
            x = ((x - x[:n].mean(0)) / (x[:n].std(0) + 1e-6)).astype(np.float64)
            rest = np.delete(x, mine, 1)
            each.append(D.r2(D.predict(rest[:n], rest[n:], x[:n, mine]), x[n:, mine]).mean())
        out.append(float(np.mean(each)))
    return out


def build(adni, map_path):
    adni, geo, t = Path(adni), Q.region_map(map_path), time.time()
    folder, bank = adni / "stage358" / "codes", adni / "bank_n4_96"
    folder.mkdir(parents=True, exist_ok=True)
    ids = P.export_of(adni / P.R_STOP.format(s=SEEDS[0], k=P.R_STOPS[SEEDS[0]] // 1000))[1]
    sizes = [len(ids[s]) for s in SPLITS]
    n, people = sizes[0], sum(sizes)
    scans = [cut(bank, view, ids, geo) for view in ("t1", "flair")]
    print(f"scans of {sizes} people, {sum(x.shape[1] for x in scans[0][0])} voxels in {REGIONS} regions, {time.time() - t:.0f} s", flush=True)
    lists = {name: [] for name in LISTS}
    grams = {k: np.zeros((2, people, people), dtype=np.float64) for k in ("V", "VL")}
    seen = {"explained": {}, "agree": {name: {"training": [], "new": []} for name in LISTS}, "overlap": {}, "sizes": sizes}
    for i in range(REGIONS):
        away = in_blocks((geo == i)[None].astype(np.float32))[0] == 0
        x = [regions[i] - regions[i][:n].mean(0) for regions, _ in scans]
        after = {None: x}  # the region's scans once each predictor's part is subtracted
        for name, (spec, k) in LISTS.items():
            if spec not in after:
                after[spec] = [left_over(v, blocks[:, away], n, *spec) for v, (_, blocks) in zip(x, scans)]
                seen["explained"].setdefault(name, []).append([float(1 - (a[n:] ** 2).sum() / (b[n:] ** 2).sum()) for a, b in zip(after[spec], x)])
            now = after[spec]
            f, agree = pairs(now, n, k)
            lists[name].append(f)
            for who, r in zip(("training", "new"), agree):
                seen["agree"][name][who].append(r.tolist())
            if name in ("O", "N"):
                for v in range(2):
                    grams["V" if name == "O" else "VL"][v] += now[v] @ now[v].T
        print(f"region {i}: {x[0].shape[1]} voxels, {int(away.sum())} blocks around it; the rest predicts "
              + ", ".join(f"{seen['explained']['N'][-1][v]:.2f} of {name}" for v, name in enumerate(("T1", "FLAIR"))) + f", {time.time() - t:.0f} s", flush=True)
    first = units(PAIRS)
    for name, parts in lists.items():
        code = np.concatenate(parts, axis=2)
        P.save(folder, name, dict(zip(SPLITS, np.split(code.astype(np.float32), np.cumsum(sizes)[:-1], axis=1))), ids, {"list": name, "predictor": LISTS[name]})
        if name in ("O", "N"):
            seen["overlap"][name] = overlap(code[:, :, first], n)
    for s in SEEDS:
        code, theirs, _ = P.export_of(adni / "stage305" / "joined" / f"{TRAINED}_s{s}.npz")
        if any(not np.array_equal(theirs[x], ids[x]) for x in SPLITS):
            raise SystemExit(f"gate V: the region codes of seed {s} hold other people")
        seen["overlap"][f"{TRAINED}_s{s}"] = overlap(np.concatenate([code[x] for x in SPLITS], axis=1), n)
    np.savez(folder / "grams.npz", **grams)
    (folder / "seen.json").write_text(json.dumps(seen))
    print(f"BUILT {len(lists)} lists of {sizes} people, {time.time() - t:.0f} s", flush=True)


# --- the reads (cluster) ---------------------------------------------------------------------------------------------


def units(k):
    """The first k of each region's MOST numbers."""
    return np.concatenate([np.arange(MOST * i, MOST * i + k) for i in range(REGIONS)])


def codes_of(adni):
    """label -> (its files, each with the units it takes or None; None; the widths of its parts, one a region), as stage 317's Reader wants them."""
    adni = Path(adni)
    a = lambda name, k=PAIRS: ((adni / "stage358" / "codes" / f"{name}.npz", units(k)), [k] * REGIONS)
    old = lambda name, w: ((adni / "stage317" / "codes" / f"{name}.npz", None), w)
    out = {"image_s0": [old("image_s0", [64])], "P32_s0": [old("P32_s0", [32] * REGIONS)], "O_s0": [a("O")], "N_s0": [a("N")]}
    for s in SEEDS:
        c = (adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), None), [32] * REGIONS
        r = (adni / "stage305" / "joined" / f"{TRAINED}_s{s}.npz", None), [32] * REGIONS
        out.update({f"{side}_s{s}": parts for side, parts in {
            WHOLE: [c], TRAINED: [r], "CO": [c, a("O")], "CN": [c, a("N")], "CX": [c, a("X")], "CO16": [c, a("O", 16)], "CN16": [c, a("N", 16)], "CO64": [c, a("O", 64)],
            "CN64": [c, a("N", 64)], "CON": [c, a("O"), a("N")], "CR": [c, r], "CRO": [c, r, a("O")], "CRN": [c, r, a("N")],
            **{f"C{name}": [c, a(name)] for name in ("N50", "N200", "O_50", "N_50", "O_200", "N_200")}}.items()})
    return {label: (tuple(file for file, _ in parts), None, sum((w for _, w in parts), [])) for label, parts in out.items()}


ONE = P.export_of


def export_of(files):
    """score305.export_of, also for several files side by side, each (path, the units it takes or None); refuses files of other people."""
    if not isinstance(files, tuple):
        return ONE(files)
    parts = []
    for path, take in files:
        code, ids, _ = ONE(path)
        parts.append((str(path), code if take is None else {s: x[:, :, take] for s, x in code.items()}, ids))
    return P.side_by_side(parts, parts[0][2]), parts[0][2], {}


class Reader(Q.Reader):
    """Stage 317's Reader on this stage's codes, each read kept in ADNI/stage358/parts."""

    def __init__(self, a):
        Q.codes_of, P.export_of = codes_of, export_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage358" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.same = Q.digest(self.same, Path(__file__).read_bytes())


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in Q.share_out(reader.codes, parts)[part]:
        t = time.time()
        _, new = reader.read(label)
        print(f"  {label}: {'read' if new else 'kept'}, {time.time() - t:.0f} s", flush=True)
    print("READ", a.part, flush=True)


def with_labels(gram, reader):
    """A ridge taught with labels on the voxels behind `gram` (their products between people), in the reader's folds: held-out R2 a measure, and on the resamples."""
    import adni_anchors as A
    import code_to_code as T
    import core281 as C

    e, v = np.linalg.eigh(gram[np.ix_(reader.rows, reader.rows)])
    x, y, held = v * np.sqrt(np.maximum(e, 0)), reader.y, reader.rows >= reader.n_train
    p = np.empty_like(y)
    for out in T.fold_list(len(y)):
        fit = np.setdiff1d(np.arange(len(y)), out)
        p[out] = D.predict(x[fit], x[out], y[fit])
    return A.r2(y[held], p[held]), A.boot_r2(y[held], p[held], A.boot_indices(int(held.sum()), seed=C.BOOT_SEED_FS))


def in_measures(files, reader):
    """How much of a region's numbers FreeSurfer's measures explain in the held-out people: the mean R2 over the region's numbers and both scans, a region."""
    code = np.concatenate([x for x in P.export_of(files)[0].values()], axis=1)[:, reader.rows].astype(np.float64)
    measures, fit = reader.y[:, : len(reader.names)], reader.rows < reader.n_train
    r2 = [D.r2(D.predict(measures[fit], measures[~fit], x[fit]), x[~fit]) for x in code]
    return np.mean(r2, 0).reshape(REGIONS, -1).mean(1).tolist()


def score(out, a):
    import core281 as C
    import width as W

    reader, late, share = Reader(a), [], {}
    res = {"r2h": {}, "r2": {}, "boot": {}}
    for label in reader.codes:
        got, new = reader.read(label)
        late += [label] * new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
        if got["share"]:
            share[label] = got["share"][0] / got["share"][1]
    folder = Path(a.adni) / "stage358" / "codes"
    with np.load(folder / "grams.npz") as grams:
        for side in ("V", "VL"):
            for v, view in enumerate(C.VIEWS):
                r2, boot = with_labels(grams[side][v], reader)
                res["r2h"].setdefault(f"{side}_s0", {})[view], res["boot"][(f"{side}_s0", view)] = {"kernel": r2}, boot
    P.DIFFS, m = DIFFS, len(reader.names)
    report = {"people": reader.people, "names": reader.names, "late": late, "share": share, "tables": {}, "seen": json.loads((folder / "seen.json").read_text())}
    report["seen"]["measures"] = {k.replace("_s0", ""): in_measures(reader.codes[k][0], reader) for k in ("O_s0", "N_s0", *(f"{TRAINED}_s{s}" for s in SEEDS))}
    for t, table in enumerate(P.TABLES):
        c, image = np.arange(t * m, (t + 1) * m), res["r2"]["image_s0"]
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        sets = {"all": readable, **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        block, each = P.summarise({k: {x: y for x, y in res[k].items() if x != "image_s0"} for k in ("r2h", "boot")}, tuple(NAMES), c, sets)
        gain = {x: np.array(each[x])[readable] - np.array(each[WHOLE])[readable] for x in ("CO", "CN", "CR")}
        alike = {x: float(np.corrcoef(gain[x], gain["CR"])[0, 1]) for x in ("CO", "CN")}
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each, "alike": alike}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({len(late)} codes read here, {len(reader.codes) - len(late)} before)", flush=True)


# --- the rule --------------------------------------------------------------------------------------------------------


def gates(sc):
    """What is wrong, in words; gate V has passed if the lists were built and read at all."""
    m = {t: {x: v["point"] for x, v in sc["tables"][t]["sides"]["all"]["M"].items()} for t in P.TABLES}
    wrong = [f"R: {NAMES[x]}, {t}: {m[t][x]:.4f}, wanted {w:.4f}" for x, want in Q.GATE.items() for t, w in want.items() if not abs(m[t][x] - w) <= Q.TOL]
    wrong += [f"R: {t}: {len(sc['tables'][t]['readable'])} readable measures, wanted {n}" for t, n in Q.READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    if not m["own"]["CX"] - m["own"]["CO"] < CONTROL:
        wrong.append(f"X: the control list gains {m['own']['CX'] - m['own']['CO']:+.3f} over the ordinary one")
    if not m["own"]["O"] >= m["own"]["P32"] - STAND_IN:
        wrong.append(f"S: the ordinary list alone reads {m['own']['O']:.3f}, plain components {m['own']['P32']:.3f}")
    return wrong


def verdict(own, whole):
    if own["point"] >= GO and own["lo"] > 0 and whole["point"] > LOSS:
        return "GO"
    return "DROP" if own["point"] < DROP else "NOT DECIDED"


def rules(path, summary=None):
    sc, show = json.loads(Path(path).read_text()), P.fmt
    wrong, said, tables = gates(sc), None, sc["tables"]
    m = {t: {x: v["point"] for x, v in tables[t]["sides"]["all"]["M"].items()} for t in P.TABLES}
    d = {t: tables[t]["sides"]["all"]["diffs"] for t in P.TABLES}
    lines = ["== Stage 358: does subtracting the other regions bring regional detail forward on ADNI?",
             "gates V, R, X, S: " + ("pass" if not wrong else "FAIL: " + "; ".join(wrong))]
    if wrong:
        lines.append("NOTHING IS DECIDED: a gate fails")
    else:
        said = verdict(d["own"][MAIN], d["whole"][MAIN])
        lines.append(f"VERDICT: {said}")
    beside = d["own"][WIDE]
    lines += [f"  new minus ordinary list beside the whole-brain code: own table {show(d['own'][MAIN])}, whole table {show(d['whole'][MAIN])}",
              f"  the same with today's trained region codes also beside: own table {show(beside)}, whole table {show(d['whole'][WIDE])}"
              + ("" if beside["lo"] > 0 else "; not above 0: today's region codes may already hold it"),
              f"  how weak a stand-in: the ordinary list alone reads {m['own']['O']:.3f} of the own table, {m['own']['O'] / m['own'][TRAINED]:.0%} of what the trained region codes read"
              f" ({m['own'][TRAINED]:.3f}); plain components {m['own']['P32']:.3f}"]
    for t in P.TABLES:
        for g, block in tables[t]["sides"].items():
            lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
            lines += [f"   {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  {NAMES[x]}" + (f"; seeds {', '.join(f'{q:.3f}' for q in v['seeds'].values())}" if len(v["seeds"]) > 1 else "")
                      for x, v in block["M"].items()]
            lines += [f"   {show(v)}  {NAMES[k.split('-')[0]]} minus {NAMES[k.split('-')[1]]}" for k, v in block["diffs"].items()]
        lines.append(f"-- {t} table: do the lists help the same measures as the trained region codes? correlation over the measures: ordinary "
                     + ", new ".join(f"{tables[t]['alike'][x]:.2f}" for x in ("CO", "CN")))
    seen = sc["seen"]
    lines.append(f"-- in the {sum(seen['sizes'][1:])} people nothing was fitted on, a mean over the regions [lowest, highest region]")
    over = lambda x: f"{np.mean(x):.2f} [{np.min(x):.2f}, {np.max(x):.2f}]"
    lines += [f"   the rest of the scan predicts {over(np.array(v)[:, 0])} of a region's T1 and {over(np.array(v)[:, 1])} of its FLAIR"
              + f" ({LISTS[k][0][0]} components{', of another person' if LISTS[k][0][1] else ''})" for k, v in seen["explained"].items()]
    lines += [f"   agreement of the first {PAIRS} pairs, {LIST_NAMES[k]}: {over(np.array(v['new'])[:, :PAIRS].mean(1))}; in the training people {over(np.array(v['training'])[:, :PAIRS].mean(1))}"
              for k, v in seen["agree"].items()]
    named = lambda k: LIST_NAMES.get(k, k.replace(TRAINED + "_s", "trained region codes, seed "))
    lines += [f"   overlap, {named(k)}: the other 15 regions predict {over(v)} of a region's numbers" for k, v in seen["overlap"].items()]
    lines += [f"   anatomy, {named(k)}: FreeSurfer's measures explain {over(v)} of a region's numbers (in the held-out people with measures)" for k, v in seen["measures"].items()]
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return said


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("build", "read", "score", "rules"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--part", default="0/1")
    for name in ("--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    if a.what == "build":
        build(*a.paths)
    elif a.what == "rules":
        rules(a.paths[0], a.summary)
    else:
        a.adni = a.paths[-1]
        read(a) if a.what == "read" else score(a.paths[0], a)


if __name__ == "__main__":
    main()
