"""Stage 317: what explains the regional code's gain? (Rules: NOTES.md, written 22 Dec before this file.)

    python plain317.py build ADNI MAP.npz                       # cluster: the new codes, into ADNI/stage317/codes
    python plain317.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV     # cluster: a share of the reads
    python plain317.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV      # cluster: the rest, the report
    python plain317.py rules SCORE.json [--summary TXT]         # PC

The codes hold one row per person and stay on the cluster. OUT.json holds aggregates only. Every finished read is kept in
ADNI/stage317/parts (R2 per measure and resample), so a pod that starts again goes on from there. Reused unchanged: stage
305's joins, reader and summary, stage 281's reads, stage 288's stopping rule, stage 187's FreeSurfer table.
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

import score305 as P

SEEDS, SPLITS = P.SEEDS, P.SPLITS
WIDTHS = (512, 256, 128, 64, 32, 16, 8)  # stage 288's, stage 272's 512 among them
REGIONS, SIZES = 16, (16, 32, 64)  # principal components per region
ALONE = tuple(range(REGIONS))  # the regions whose 32 units are also read alone
MAP_SHA = "f328bd4c6074"  # GEO16's bytes, as region305.py checks them
ER, RS = P.ER, P.RS
NAMES = {ER: "regional code (E's network in 16 regions)", RS: "whole-brain code (R_stop)", "N21": "21 whole-brain networks joined",
         "S1": "one 32-unit whole-brain network", "S2": "two of them joined", "S3": "three of them joined",
         "P32": "region components, 16 x 32", "P16": "region components, 16 x 16", "P64": "region components, 16 x 64",
         "W512": "whole-scan components, 512", "EP": "regional code + region components (16 x 32)"}
SIDES = tuple(NAMES)
DIFFS = ((ER, "N21"), (ER, "P32"), (ER, "P16"), (ER, "P64"), (ER, RS), (ER, "W512"), ("N21", RS), ("P32", RS), ("P32", "W512"),
         (RS, "W512"), ("EP", ER), ("EP", "P32"))
SIXTEEN, COUNTS = 16, (1, 2, 3)
GATE = {ER: {"whole": 0.328524, "own": 0.283182}, RS: {"whole": 0.284570, "own": 0.233423}}  # stage 305, this reader
READABLE, TOL = {"whole": 192, "own": 37}, 0.002
FAR, NEAR = 0.03, 0.01


# --- the new codes (cluster) -----------------------------------------------------------------------------------------


def components(rows, n_train, k):
    """`rows` (people, voxels), training people first, on the training people's top k principal components: stage 156's
    pcs, worked out through products between people (no basis is formed). `rows` is centred in place."""
    rows -= rows[:n_train].mean(0)
    products = (rows @ rows[:n_train].T).astype(np.float64)
    values, vectors = np.linalg.eigh(products[:n_train])
    top = np.argsort(values)[::-1][:k]
    return products @ vectors[:, top] / np.sqrt(np.maximum(values[top], 1e-12))


def networks(adni):
    """{(width, seed): (name, code, ids)} of the 21 whole-brain networks at stage 288's stopping points (gate N)."""
    import score288 as W

    stops, out = W.stops_of(W.curves_of(adni)), {}
    for s in SEEDS:
        for w in WIDTHS:
            step = stops.get(f"{w}_{s}")
            code, ids, meta = P.export_of(W.ckpt_export(adni, w, s, step))
            if (meta["step"], meta["units"]) != (step, w) or f"_c{w}_" not in meta["run"] or f"_s{s}_" not in meta["run"] + "_" \
                    or code["train"].shape[2] != w or (w == 512 and step != P.R_STOPS[s]):
                raise SystemExit(f"gate N: {w} units, seed {s}, step {step}: the file records {meta}")
            out[w, s] = (f"{w} units s{s}", code, ids)
    return out, stops


def region_map(path):
    geo = np.load(path)["GEO16"]
    have = hashlib.sha256(geo.tobytes()).hexdigest()[:12]
    if have != MAP_SHA:
        raise SystemExit(f"gate V: {path} is not stage 305's map ({have})")
    return geo


def scans(bank, view, ids):
    """One view of every person as (people, voxels), training people first, after checking who they are (gate V)."""
    files = []
    for s in SPLITS:
        who = np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str)
        if not np.array_equal(who, ids[s]):
            raise SystemExit(f"gate V: the {s} scans are not the codes' people in their order")
        files.append(np.load(f"{bank}/{s}_{view}.npy", mmap_mode="r"))
    out = np.empty((sum(len(f) for f in files), int(np.prod(files[0].shape[1:]))), dtype=np.float32)
    at = 0
    for f in files:
        for i in range(0, len(f), 64):
            chunk = np.asarray(f[i : i + 64], dtype=np.float32)
            out[at : at + len(chunk)] = chunk.reshape(len(chunk), -1)
            at += len(chunk)
    return out, files[0].shape[1:]


def build(adni, map_path):
    import adni_anchors as A

    adni = Path(adni)
    folder, bank = adni / "stage317" / "codes", adni / "bank_n4_96"
    folder.mkdir(parents=True, exist_ok=True)
    nets, stops = networks(adni)
    ids = nets[512, SEEDS[0]][2]
    sizes = [len(ids[s]) for s in SPLITS]

    def put(label, parts, widths):
        P.save(folder, label, P.side_by_side(parts, ids), ids, {"parts": [int(w) for w in widths]})

    def cut(views):  # (people, units) per view -> stage 305's code
        x = np.stack(views).astype(np.float32)
        return dict(zip(SPLITS, np.split(x, np.cumsum(sizes)[:-1], axis=1)))

    put("N21_s0", [nets[w, s] for s in SEEDS for w in WIDTHS], WIDTHS * len(SEEDS))
    for i, s in enumerate(SEEDS):
        put(f"S1_s{s}", [nets[32, s]], [32])
        put(f"S2_s{s}", [nets[32, s], nets[32, SEEDS[(i + 1) % 3]]], [32, 32])
    put("S3_s0", [nets[32, s] for s in SEEDS], [32] * 3)
    print(f"{len(nets)} whole-brain networks at steps {stops}", flush=True)
    geo, regional, whole = region_map(map_path).ravel(), [], []
    for view in ("t1", "flair"):
        t = time.time()
        x, shape = scans(bank, view, ids)
        if x.shape[1] != geo.size:
            raise SystemExit(f"gate V: scans of {shape}, a map of {geo.size} voxels")
        regional.append([components(x[:, geo == i], sizes[0], max(SIZES)) for i in range(REGIONS)])
        whole.append(components(x, sizes[0], 512))
        print(f"{view}: components of {REGIONS} regions and of the whole scan, {time.time() - t:.0f} s", flush=True)
    for k in SIZES:
        put(f"P{k}_s0", [("components", cut([np.hstack([r[:, :k] for r in view]) for view in regional]), ids)],
            [min(k, r.shape[1]) for r in regional[0]])
    k = whole[0].shape[1]
    put("W512_s0", [("components", cut(whole), ids)], [32] * (k // 32) + [k % 32] * (k % 32 > 0))
    region32 = P.export_of(folder / "P32_s0.npz")
    for s in SEEDS:
        code, theirs, _ = P.export_of(adni / "stage305" / "joined" / f"{ER}_s{s}.npz")
        put(f"EP_s{s}", [(f"ER s{s}", code, theirs), ("P32", *region32[:2])], [32] * (2 * REGIONS))
    image = A.image_scores(str(bank))
    put("image_s0", [("image", {s: image[s] for s in SPLITS}, {s: image[f"ids_{s}"] for s in SPLITS})], [image["train"].shape[2]])
    print("BUILT", len(list(folder.glob("*.npz"))), "codes of", sizes, "people", flush=True)


# --- the reads (cluster) ---------------------------------------------------------------------------------------------


def codes_of(adni):
    """label -> (file, the columns it takes or None, the widths of its joined parts)."""
    adni, out = Path(adni), {}
    joined = adni / "stage305" / "joined"
    for s in SEEDS:
        out[f"{ER}_s{s}"] = (joined / f"{ER}_s{s}.npz", None, [32] * REGIONS)
        out[f"{RS}_s{s}"] = (adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), None, [32] * REGIONS)
        for i in ALONE:
            out[f"G{i:02d}_s{s}"] = (joined / f"{ER}_s{s}.npz", slice(32 * i, 32 * i + 32), [32])
    for path in sorted((adni / "stage317" / "codes").glob("*_s*.npz")):
        with np.load(path) as d:
            out[path.stem] = (path, None, json.loads(str(d["meta"]))["parts"])
    return out


def cost(entry):
    return 15 + sum(entry[2]) / 10  # seconds of one read, roughly: only used to share the reads out


def share_out(codes, parts):
    """The labels in `parts` lists of about equal cost, the longest reads first."""
    lists, load = [[] for _ in range(parts)], [0.0] * parts
    for label in sorted(codes, key=lambda k: (-cost(codes[k]), k)):
        i = int(np.argmin(load))
        lists[i].append(label)
        load[i] += cost(codes[label])
    return lists


def block_kernel(x_train, x_held, gammas, alphas, widths):
    """score305.block_kernel for joined parts of any widths: panel_check.LooKernel, plus per gamma the mean of one RBF
    kernel per part."""
    import panel_check

    kern = panel_check.LooKernel(x_train, x_held, gammas=gammas, alphas=alphas)
    a, b = kern.design_train[:, 1:], kern.design_test[:, 1:]
    if a.shape[1] != sum(widths):
        raise ValueError(f"{a.shape[1]} units, parts of {widths}")
    if len(widths) == 1:
        return kern
    cuts = np.cumsum([0, *widths])

    def distances(p, q):
        return [np.maximum((p[:, c] ** 2).sum(1)[:, None] + (q[:, c] ** 2).sum(1)[None] - 2 * p[:, c] @ q[:, c].T, 0)
                for c in (slice(i, j) for i, j in zip(cuts[:-1], cuts[1:]))]

    fit, held = distances(a, a), distances(b, a)
    for g in gammas:
        lam, vec = np.linalg.eigh(np.mean([np.exp(-g / w * d) for w, d in zip(widths, fit)], axis=0))
        kern.kernels[("blocks", g)] = (np.maximum(lam, 0.0), vec, np.mean([np.exp(-g / w * d) for w, d in zip(widths, held)], axis=0))
    return kern


class Reader:
    """Stage 305's people, tables and reader, one code at a time, each read kept in ADNI/stage317/parts."""

    def __init__(self, a):
        import adni_anchors as A
        import own_parts as O
        import shared_measures as SM

        self.codes = codes_of(a.adni)
        self.folder = Path(a.adni) / "stage317" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.ids = P.export_of(self.codes[f"{RS}_s{SEEDS[0]}"][0])[1]
        train, held = self.ids["train"], np.concatenate([self.ids["val"], self.ids["test"]])
        values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)  # from here to y: as score305.anatomy
        raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
        self.names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, train, held, {s for s in values if s in near})
        self.n_train, self.people = len(train), {"train": len(rows_tr), "heldout": len(rows_he)}
        self.rows = np.concatenate([rows_tr, self.n_train + rows_he])
        self.y = np.hstack([np.vstack(O.own(x_tr, x_he, k)[:2]) for k in (0, P.OWN_K)])
        P.block_kernel = block_kernel  # the one change to stage 305's reader: parts of any width
        rounded = np.round(self.y / (self.y.std(0) + 1e-12), 3) + 0.0  # another node may differ in the last bits
        self.same = digest(*(Path(m.__file__).read_bytes() for m in (P,)), Path(__file__).read_bytes(), self.rows, self.n_train, rounded)

    def read(self, label):
        import core281 as C
        import score260

        path, columns, widths = self.codes[label]
        code, theirs, _ = P.export_of(path)
        if any(not np.array_equal(theirs[s], self.ids[s]) for s in SPLITS):
            raise SystemExit(f"{label}: other people, or another order")
        x = [code[s][:, :, columns] if columns else code[s] for s in SPLITS]
        rep = ("code", x[0].shape[2], None, x[0], np.concatenate(x[1:], axis=1))
        key = digest(self.same, label, widths, *(np.asarray(C.bank_rows(rep, v))[self.rows] for v in range(len(C.VIEWS))))
        kept = self.folder / f"{label}.pkl"
        try:
            old = pickle.loads(kept.read_bytes())
        except Exception:  # not there yet, or not whole: read again
            old = {}
        if old.get("key") == key:
            return old["result"], False
        predict = C.predict_k("old") if label == "image_s0" else P.predict_blocks(widths)
        score260.RECORD.clear()
        P.BLOCK_SHARE.pop(label, None)
        got = C.read_group({label: rep}, self.rows, self.n_train, self.y, predict, labels=[label], boot_seed=C.BOOT_SEED_FS)
        result = {"r2h": got["r2h"][label], "r2": got["r2"][label], "share": P.BLOCK_SHARE.get(label),
                  "boot": {} if label[0] == "G" else {v: got["boot"][(label, v)] for v in C.VIEWS}}
        new = self.folder / f"{label}.{os.uname().nodename}.new"
        new.write_bytes(pickle.dumps({"key": key, "result": result}))
        os.replace(new, kept)
        return result, True


def digest(*parts):
    h = hashlib.sha256()
    for x in parts:
        h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else x if isinstance(x, bytes) else repr(x).encode())
    return h.hexdigest()


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in share_out(reader.codes, parts)[part]:
        t = time.time()
        _, new = reader.read(label)
        print(f"  {label}: {'read' if new else 'kept'}, {time.time() - t:.0f} s", flush=True)
    print("READ", a.part, flush=True)


def line_weights(at=SIXTEEN):
    """w with sum(w * M(1, 2, 3 networks)) = the least-squares line in log(networks), read at `at` networks."""
    x = np.log(COUNTS)
    return 1 / len(x) + (np.log(at) - x.mean()) * (x - x.mean()) / ((x - x.mean()) ** 2).sum()


def flattening_weights(at=SIXTEEN):
    """The same for M = a - b / networks, which levels off."""
    x = 1 / np.array(COUNTS)
    return 1 / len(x) + (1 / at - x.mean()) * (x - x.mean()) / ((x - x.mean()) ** 2).sum()


def score(out, a):
    import core281 as C
    import width as W

    reader, late = Reader(a), []
    res = {"r2h": {}, "r2": {}, "boot": {}}
    share = {}
    for label in reader.codes:
        got, new = reader.read(label)
        late += [label] * new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
        if got["share"]:
            share[label] = got["share"][0] / got["share"][1]
    m = len(reader.names)
    P.DIFFS = DIFFS
    report = {"people": reader.people, "names": reader.names, "late": late, "share": share, "tables": {}}
    for t, table in enumerate(P.TABLES):
        c = np.arange(t * m, (t + 1) * m)
        image = res["r2"]["image_s0"]
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        sets = {"all": readable, **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        sides = {k: v for k, v in res["r2h"].items() if k[0] != "G" and k != "image_s0"}
        block, each = P.summarise({"r2h": sides, "boot": res["boot"]}, SIDES, c, sets)
        lines = {}
        for name, weights in (("line", line_weights()), ("flattening", flattening_weights())):
            for g, keep in sets.items():
                if len(keep):
                    of = {x: (each[x], C.code_boot(res, [k for k in sides if k.rsplit("_s", 1)[0] == x])[:, c]) for x in (ER, "S1", "S2", "S3")}
                    mean = {x: (float(np.asarray(e)[keep].mean()), b[:, keep].mean(1)) for x, (e, b) in of.items()}
                    at = [sum(w * mean[f"S{n}"][i] for w, n in zip(weights, COUNTS)) for i in (0, 1)]
                    lines.setdefault(name, {})[g] = {"M": P.interval(at[0], at[1]), "diff": P.interval(mean[ER][0] - at[0], mean[ER][1] - at[1])}
        alone = {f"G{i:02d}": np.median([np.mean([res["r2h"][f"G{i:02d}_s{s}"][v]["kernel"][c] for v in C.VIEWS], axis=0) for s in SEEDS], axis=0).tolist()
                 for i in ALONE}
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "sixteen": lines, "per_measure": each, "regions": alone}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items())
              + f"; the line at sixteen {lines['line']['all']['M']['point']:.3f}", flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({len(late)} codes read here, {len(reader.codes) - len(late)} before)", flush=True)


# --- the rule (PC) ---------------------------------------------------------------------------------------------------


def word(d):
    if d["point"] >= FAR and d["lo"] > 0:
        return "not enough"
    if d["point"] <= NEAR and d["hi"] < FAR:
        return "enough"
    return "unclear"


def networks_word(joined, line):
    """(a) in one table: not enough needs the 21 networks and the line at sixteen; enough needs the 21 networks."""
    joined, line = word(joined), word(line)
    return "enough" if joined == "enough" else "not enough" if joined == line == "not enough" else "unclear"


def components_word(sizes):
    """(b) in one table, from its three sizes: not enough needs all of them, enough any one."""
    return "enough" if "enough" in sizes else "not enough" if set(sizes) == {"not enough"} else "unclear"


def reading(a, b):
    """The verdict from each explanation's words, one per table."""
    said = (["many networks do as well; regions are not needed"] if set(a) == {"enough"} else []) \
        + (["regions without training do as well"] if set(b) == {"enough"} else [])
    if said:
        return "; ".join(said)
    if set(a) == set(b) == {"not enough"}:
        return "the gain needs both the regions and the training"
    return "no single reading: see each table"


def gates(sc):
    problems = []
    for side, tables in GATE.items():
        for t, m in tables.items():
            have = sc["tables"][t]["sides"]["all"]["M"].get(side, {}).get("point", float("nan"))
            if not abs(have - m) <= TOL:
                problems.append(f"{NAMES[side]}, {t}: {have:.6f}, wanted {m:.6f}")
    problems += [f"{t}: {len(sc['tables'][t]['readable'])} readable measures, wanted {n}" for t, n in READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    return problems


def rules(path, summary=None):
    sc, show = json.loads(Path(path).read_text()), P.fmt
    problems, verdict = gates(sc), None
    lines = ["== Stage 317: what explains the regional code's gain?", f"gate R: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)} (gates N and V passed when the codes were built)"]
    if problems:
        lines.append("NOT READ: a gate fails")
    else:
        d = {t: sc["tables"][t]["sides"]["all"]["diffs"] for t in P.TABLES}
        line = {t: sc["tables"][t]["sixteen"]["line"]["all"] for t in P.TABLES}
        a = [networks_word(d[t][f"{ER}-N21"], line[t]["diff"]) for t in P.TABLES]
        size = {t: {k: d[t][f"{ER}-P{k}"] for k in SIZES} for t in P.TABLES}
        b = [components_word([word(x) for x in size[t].values()]) for t in P.TABLES]
        verdict = reading(a, b)
        lines.append(f"VERDICT: {verdict}")
        gain = {t: d[t][f"{ER}-{RS}"]["point"] for t in P.TABLES}
        back = lambda t, x: 1 - x["point"] / gain[t]  # the share of the gain an explanation wins back
        for i, t in enumerate(P.TABLES):
            x, y = d[t][f"{ER}-N21"], line[t]["diff"]
            lines += [f"  {t} (the gain is {gain[t]:+.3f}); what the regional code still reads beyond each explanation:",
                      f"    (a) many networks: {a[i]}. 21 joined {show(x)} ({word(x)}; wins back {back(t, x):.0%}); the line at sixteen {show(y)} ({word(y)}; {back(t, y):.0%})",
                      f"    (b) regions without training: {b[i]}. Components a region: "
                      + "; ".join(f"{k} {show(z)} ({word(z)}; wins back {back(t, z):.0%})" for k, z in size[t].items())]
        for t in P.TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
                lines += [f"   {m['point']:.3f}  {NAMES[x]}" + (f"; copies {', '.join(f'{v:.3f}' for v in m['seeds'].values())}" if len(m["seeds"]) > 1 else "") for x, m in block["M"].items()]
                lines += [f"   {v[g]['M']['point']:.3f}  sixteen 32-unit whole-brain networks, continued by {'a straight line in the logarithm' if k == 'line' else 'a curve that levels off'}"
                          for k, v in sc["tables"][t]["sixteen"].items()]
                lines += [f"   {show(v)}  {NAMES[k.split('-')[0]]} minus {NAMES[k.split('-')[1]]}" for k, v in block["diffs"].items()]
        lines.append("-- each region's 32 units alone: mean held-out R2 over the readable measures, whole and own")
        for r in sc["tables"]["whole"]["regions"]:
            means = [np.asarray(sc["tables"][t]["regions"][r])[sc["tables"][t]["readable"]].mean() for t in P.TABLES]
            lines.append(f"   {r.lower()}: {means[0]:.3f}, {means[1]:.3f}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return verdict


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
