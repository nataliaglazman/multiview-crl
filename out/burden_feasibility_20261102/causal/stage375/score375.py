"""Stage 375's scorer (rules: causal/stage375/NOTES.md, frozen before any score).

    python score375.py madeup ADNI                      # gate 3
    python score375.py join ADNI MAPS.npz BOXES.npz     # gate 1, the codes side by side
    python score375.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV [--part 0/4]
    python score375.py rules SCORE.json [--summary TXT] # PC

Reader, people, tables, resamples: stage 330's. Codes and reads stay on the cluster; OUT.json holds aggregates only.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

import plain317 as Q
import score305 as P

SEEDS, SPLITS, MARK, TOL = (42, 1, 2), ("train", "val", "test"), 0.03, 0.002
PAIRS = ((42, 1), (42, 2), (1, 2))
VOLUMES = {"F": "stage330/joined/F16_s{s}.npz", "R": "stage305/joined/R512_s{s}.npz"}
ONE = {"S": "stage330/joined/F64at512_s42.npz", "L": "stage330/joined/F64_s42.npz", "B": "stage330/joined/B64at512_s42.npz"}
FEATURES = "stage256/simclr_box_features.npz"
K, REGIONS = 32, 16
HIPPO = ("ST29SV", "ST88SV")
SPLIT_UP = {"hippocampus": HIPPO, "amygdala": ("ST12SV", "ST71SV"), "entorhinal": ("ST24CV", "ST24TA", "ST83CV", "ST83TA"),
            "parahippocampal": ("ST44CV", "ST44TA", "ST103CV", "ST103TA")}
B_SET, A_SET = "12 medial temporal own parts", "hippocampus own part, mean of left and right"
MAIN = {"B": ("FS", "FF", B_SET), "A": ("FV", "FF", A_SET)}
NAMES = {"F": "big regions, one copy", "FF": "big + a second copy", "FFF": "big, three copies", "FS": "big + small regions (512)", "FV": "big + public features (512)",
         "FSV": "big + small + public", "FL": "big + small regions (2,048)", "FB": "big + blurred small regions (512)", "V": "public features alone", "S": "small regions alone (512)",
         "R": "2 mm big, one copy", "RR": "2 mm big + a second copy", "RB": "2 mm big + blurred small regions (512)", "RV": "2 mm big + public features (512)"}
GAINS = (("FS", "FF"), ("FV", "FF"), ("FF", "F"), ("FS", "F"), ("FV", "F"), ("FB", "FF"), ("FL", "FFF"), ("FSV", "FFF"), ("RB", "RR"), ("RV", "RR"), ("RR", "R"))


def labels():
    out = {}
    for s in SEEDS:
        for side, more in (("F", ()), ("FS", "S"), ("FV", "V"), ("FSV", "SV"), ("FL", "L"), ("FB", "B"), ("R", ()), ("RB", "B"), ("RV", "V")):
            out[f"{side}_s{s}"] = [(side[0], s), *((m, None) for m in more)]
    for a, b in PAIRS:
        for x in "FR":
            out[f"{x}{x}_s{a}{b}"] = [(x, a), (x, b)]
    return out | {"FFF_s0": [("F", s) for s in SEEDS], "V_s0": [("V", None)], "S_s0": [("S", None)]}


def verdict(d):
    if d["point"] >= MARK and d["lo"] > 0:
        return "adds something"
    return "nothing worth having" if d["hi"] < MARK else "can't tell"


# --- the codes (cluster) ---------------------------------------------------------------------------------------------


def region_of_box(maps, boxes):
    big, small = np.load(maps)["GEO16"], np.load(boxes)["GEO256"]
    if big.shape != small.shape or not np.array_equal(big >= 0, small >= 0):
        raise SystemExit("gate 1: the two region maps do not cover the same voxels")
    return np.array([np.bincount(big[small == b], minlength=REGIONS).argmax() for b in range(small.max() + 1)])


def public(path, region, ids):
    from scipy.linalg import hadamard

    with np.load(path) as d:
        x, who = d["features"], d["ids"].astype(str)
    if not np.array_equal(who, np.concatenate([ids[s] for s in SPLITS])):
        raise SystemExit("gate 1: the public feature file holds other people, or another order")
    if x.shape != (2, len(region), len(who), 128) or not np.isfinite(x).all():
        raise SystemExit(f"gate 1: public features of shape {x.shape}, or not finite")
    cuts, turn, blocks = np.cumsum([len(ids[s]) for s in SPLITS])[:-1], (hadamard(K) / np.sqrt(K)).astype(np.float32), []
    for g in range(REGIONS):
        at = np.flatnonzero(region == g)
        rows = x[:, at].transpose(0, 2, 1, 3).reshape(2, len(who), -1).astype(np.float32)
        top = P.components(dict(zip(SPLITS, np.split(rows, cuts, axis=1))), K)
        blocks.append({s: v @ turn for s, v in top.items()})
    return {s: np.concatenate([b[s] for b in blocks], axis=2) for s in SPLITS}


def join(adni, maps, boxes):
    adni = Path(adni)
    folder = adni / "stage375" / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    ids = P.export_of(adni / P.R_STOP.format(s=42, k=P.R_STOPS[42] // 1000))[1]
    parts = {}
    for x, form in VOLUMES.items():
        for s in SEEDS:
            parts[x, s] = (f"{x} s{s}", *P.export_of(adni / form.format(s=s))[:2], [32] * 16)
    for x, name in ONE.items():
        parts[x, None] = (x, *P.export_of(adni / name)[:2], [32 if x == "L" else 8] * 64)
    region = region_of_box(maps, boxes)
    parts["V", None] = ("V", public(adni / FEATURES, region, ids), ids, [K] * REGIONS)
    for (x, _), (name, code, _, widths) in parts.items():
        if code["train"].shape[2] != sum(widths):
            raise SystemExit(f"{name}: {code['train'].shape[2]} numbers, not {sum(widths)}")
    for label, members in labels().items():
        code = P.side_by_side([parts[m][:3] for m in members], ids)  # gate 1: refuses other people or another order
        new = folder / f"{label}.{os.getpid()}.new.npz"
        np.savez(new, **{f"code_{s}": code[s] for s in SPLITS}, **{f"ids_{s}": ids[s] for s in SPLITS}, meta=json.dumps({"parts": sum((parts[m][3] for m in members), [])}))
        os.replace(new, folder / f"{label}.npz")
    print("boxes per region", np.bincount(region, minlength=REGIONS).tolist())
    print("JOINED", len(labels()), "codes; people", [len(ids[s]) for s in SPLITS], flush=True)


def codes_of(adni):
    adni = Path(adni)
    out = {f"{P.RS}_s42": (adni / P.R_STOP.format(s=42, k=P.R_STOPS[42] // 1000), None, [32] * 16)}  # the reader takes its people from this one
    for label in labels():
        path = adni / "stage375" / "joined" / f"{label}.npz"
        with np.load(path) as d:
            out[label] = (path, None, json.loads(str(d["meta"]))["parts"])
    return out


class Reader(Q.Reader):
    def __init__(self, a):
        Q.codes_of = codes_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage375" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


# --- made-up data (gate 3) -------------------------------------------------------------------------------------------


def madeup():
    """Three copies of a code that holds 24 latents with noise. The measures need those latents and one more, z. Partners: another copy; columns that hold z; noise."""
    import core281 as C
    import adni_anchors as A

    P.block_kernel = Q.block_kernel
    n_train, n = 710, 982
    rng = np.random.default_rng(375)
    base, z = rng.standard_normal((n, 24)), rng.standard_normal((n, 4))
    unit = lambda v: v / v.std(0)
    y = unit(base @ rng.standard_normal((24, 4))) * 0.45 + unit(z @ rng.standard_normal((4, 4))) * 0.45 + 0.77 * rng.standard_normal((n, 4))
    mix = lambda src, noise: np.stack([src @ rng.standard_normal((src.shape[1], 512)) / np.sqrt(src.shape[1]) + noise * rng.standard_normal((n, 512)) for _ in range(2)])
    copies = {s: mix(base, 1.5) for s in SEEDS}
    planted, noise = mix(z, 1.5), rng.standard_normal((2, n, 512))
    sides = {"copy": [(copies[a], copies[b]) for a, b in PAIRS], "planted": [(copies[s], planted) for s in SEEDS], "noise": [(copies[s], noise) for s in SEEDS]}
    got = {}
    for side, runs in sides.items():
        reads = []
        for i, two in enumerate(runs):
            x = np.concatenate(two, axis=2)
            rep = ("code", x.shape[2], None, x[:, :n_train], x[:, n_train:])
            r = C.read_group({"m": rep}, np.arange(n), n_train, y, P.predict_blocks([32] * 32), labels=["m"], boot_seed=C.BOOT_SEED_FS)
            reads.append((np.mean([r["r2h"]["m"][v]["kernel"].mean() for v in C.VIEWS]), np.mean([r["boot"][("m", v)].mean(1) for v in C.VIEWS], axis=0)))
        got[side] = (np.mean([r[0] for r in reads]), np.mean([r[1] for r in reads], axis=0))
    out = {}
    for side in ("planted", "noise"):
        out[side] = P.interval(got[side][0] - got["copy"][0], got[side][1] - got["copy"][1])
        print(f"made-up, {side} against a second copy: {P.fmt(out[side])}: {verdict(out[side])}", flush=True)
    if verdict(out["planted"]) != "adds something" or verdict(out["noise"]) == "adds something":
        raise SystemExit("gate 3 fails")
    print("MADEUP PASSES", flush=True)
    return out


# --- reading and report ----------------------------------------------------------------------------------------------


def mean_of(results, columns, view=None):
    """Mean over the copies, the scans and the columns: (R2, the same on each resample)."""
    views = [view] if view else ["T1", "FLAIR"]
    return (float(np.mean([np.asarray(r["r2h"][v]["kernel"])[columns].mean() for r in results for v in views])),
            np.mean([np.asarray(r["boot"][v])[:, columns].mean(1) for r in results for v in views], axis=0))


def gap(a, b):
    return max(float(np.abs(np.asarray(a["r2h"][v]["kernel"]) - np.asarray(b["r2h"][v]["kernel"])).max()) for v in ("T1", "FLAIR"))


def score(out, a):
    reader = Reader(a)
    todo = sorted(labels(), key=lambda k: -sum(reader.codes[k][2]))
    if a.part:
        i, n = map(int, a.part.split("/"))
        for label in todo[i::n]:
            reader.read(label)
            print("read", label, flush=True)
        return print("READ", a.part, flush=True)
    got = {label: reader.read(label)[0] for label in todo}
    adni = Path(a.adni)
    past = json.loads((adni / "stage330" / "score_r2.json").read_text())
    if reader.names != past["names"] or reader.people != past["people"]:
        raise SystemExit("gate 2: other people or measures than stage 330's")
    old = lambda stage, s: pickle.loads((adni / stage / "parts" / f"F16_s{s}.pkl").read_bytes())["result"]
    gaps = {f"stage330 s{s}": gap(old("stage330", s), got[f"F_s{s}"]) for s in SEEDS} | {"stage368 s42": gap(old("stage368", 42), got["F_s42"])}
    if max(gaps.values()) > TOL:
        raise SystemExit(f"gate 2: a saved code reads away from its saved numbers: {gaps}")
    m, at = len(reader.names), {n: i for i, n in enumerate(reader.names)}
    own = lambda names: np.array([m + at[n] for n in names])
    sets = {B_SET: own(P.GROUPS["medial temporal"]), A_SET: own(HIPPO), **{f"{k}, own": own(v) for k, v in SPLIT_UP.items() if k != "hippocampus"},
            "hippocampus left, own": own(HIPPO[:1]), "hippocampus right, own": own(HIPPO[1:]), "whole hippocampus": np.array([at[n] for n in HIPPO]),
            "37 own parts": m + np.array(past["tables"]["own"]["readable"]), "ventricles, own (6)": own(P.GROUPS["ventricles"])}
    side = {}
    for label in todo:
        side.setdefault(label.split("_s")[0], []).append(label)
    report = {"people": reader.people, "gaps": gaps, "sets": {}, "copies": side}
    for name, columns in sets.items():
        block = {"measures": len(columns), "reads": {}, "gains": {}, "by scan": {}, "by base": {}}
        for view in (None, "T1", "FLAIR"):
            of = {k: mean_of([got[x] for x in v], columns, view) for k, v in side.items()}
            if view is None:
                block["reads"] = {k: P.interval(*v) for k, v in of.items()}
            for x, y in GAINS:
                block["gains" if view is None else "by scan"][f"{x} - {y}" + (f", {view}" if view else "")] = P.interval(of[x][0] - of[y][0], of[x][1] - of[y][1])
        for x in ("FS", "FV"):
            for s in SEEDS:
                p, q = mean_of([got[f"{x}_s{s}"]], columns), mean_of([got[f"FF_s{a}{b}"] for a, b in PAIRS if s in (a, b)], columns)
                block["by base"][f"{x} - FF, base {s}"] = P.interval(p[0] - q[0], p[1] - q[1])
        report["sets"][name] = block
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


def rules(path, summary=None):
    sc = json.loads(Path(path).read_text())
    lines = [f"== Stage 375. {sc['people']}; gate 2, largest distance from saved reads: {max(sc['gaps'].values()):.1e}"]
    words = {}
    for q, (x, y, name) in MAIN.items():
        d = sc["sets"][name]["gains"][f"{x} - {y}"]
        words[q] = verdict(d)
        lines.append(f"QUESTION {q}, {name}: {NAMES[x]} minus {NAMES[y]}: {P.fmt(d)}: {words[q].upper()}")
    for name, b in sc["sets"].items():
        lines.append(f"-- {name} ({b['measures']})")
        lines += [f"   {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  {NAMES[k]}" for k, v in b["reads"].items()]
        lines += [f"   {P.fmt(v)}  {k}" for part in ("gains", "by base", "by scan") for k, v in b[part].items()]
    print("\n".join(lines))
    if summary:
        Path(summary).write_text("\n".join(lines) + "\n")
    return words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("madeup", "join", "score", "rules"))
    p.add_argument("paths", nargs="*")
    for name in ("--part", "--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    if a.what == "madeup":
        madeup()
    elif a.what == "join":
        join(*a.paths)
    elif a.what == "score":
        a.adni = a.paths[-1]
        score(a.paths[0], a)
    else:
        rules(a.paths[0], a.summary)


if __name__ == "__main__":
    main()
