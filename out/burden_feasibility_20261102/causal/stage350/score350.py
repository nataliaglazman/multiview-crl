"""Stage 350's reading scorer (rules: causal/stage350/NOTES.md, written before this code and any run).

    python score350.py join ADNI [--mock]                                                    # cluster: the sixteen networks side by side
    python score350.py read ADNI [--mock] --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV     # cluster: a share of the reads
    python score350.py score OUT.json ADNI [--mock] --anchors CSV --freesurfer CSV --manifest CSV      # cluster: the rest, the report
    python score350.py rules SCORE.json [--summary TXT]                                      # anywhere

--mock puts stage 288's three networks at several steps in the places of the sixteen (to try the scorer; it says nothing about the question)
and works in adni/stage350/mock/. The codes hold one row per person and stay on the cluster; OUT.json holds totals only. Reused unchanged:
stage 317's reader, words and tables (stage 305's people, measures, kernels and resamples).
"""

import argparse
import json
from pathlib import Path

import numpy as np

import plain317 as Q
import score305 as P

SEEDS = (42, 1, 2, *range(3, 16))
RUN = "adni_n4_96_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"
MOCK = [(42, None), (1, None), (2, None)] + [(s, k) for k in (4, 6, 10, 12, 14) for s in (42, 1, 2)][:13]  # stage 288's networks: seed, thousands of steps
STEPS = tuple(range(0, 20001, 2000))
ER, RS, W = P.ER, P.RS, "W16"
NAMES = {ER: "ER, 16 regions", W: "W16, 16 whole-brain networks", RS: "R_stop, one whole-brain network of 512 numbers", "S1": "one small whole-brain network", "S2": "two joined", "S3": "three joined"}
DIFFS = ((ER, W), (W, RS), (ER, RS), (W, "S3"), (ER, "S3"))
DRAWS = {2: 16, 4: 16, 8: 16}
SMALL = {"S1": {"whole": 0.228131, "own": 0.158576}, "S2": {"whole": 0.251977, "own": 0.179879}, "S3": {"whole": 0.263560, "own": 0.191237}}  # stage 317's score.json
GATE = {**Q.GATE, **SMALL}
BEFORE = {"whole": (0.319, 0.276), "own": (0.241, 0.203)}  # stage 317's line and curve at sixteen
WORDS = {"not enough": "MORE NETWORKS ARE NOT ENOUGH", "enough": "MORE NETWORKS ARE ENOUGH", "unclear": "UNCLEAR"}


def home(adni, mock):
    return Path(adni) / "stage350" / ("mock" if mock else "")


def ladder():
    """{label: the networks (0 to 15) joined}: each alone, 16 different random sets of 2, 4 and 8, and each left out in turn."""
    r, out = np.random.default_rng(350), {f"K01d{i:02d}_s0": [i] for i in range(16)}
    for n, k in DRAWS.items():
        seen = []
        while len(seen) < k:
            pick = sorted(int(i) for i in r.choice(16, n, replace=False))
            if pick not in seen:
                seen.append(pick)
        out.update({f"K{n:02d}d{i:02d}_s0": pick for i, pick in enumerate(seen)})
    out.update({f"K15d{i:02d}_s0": [j for j in range(16) if j != i] for i in range(16)})
    return out


# --- the codes (cluster) ---------------------------------------------------------------------------------------------


def one_network(adni, seed, stops):
    """The file and stopping step of one of the sixteen (gate: runs), or a refusal."""
    adni = Path(adni)
    if seed in P.SEEDS:
        step = stops[f"32_{seed}"]
        return adni / "stage288/exports_ckpt" / f"{RUN.format(s=seed)}_step{step // 1000}k.npz", step, adni / "runs" / RUN.format(s=seed) / "report.json"
    c = json.loads((adni / "stage350/curves" / f"s{seed}.json").read_text())
    step = min((r["heldout_loss"], r["step"]) for r in c["curve"] if r["step"] > 0)[1]
    if tuple(r["step"] for r in c["curve"]) != STEPS or (c["stop"], c["seed"]) != (step, seed) or not (adni / f"stage350/DONE_s{seed}").exists():
        raise SystemExit(f"gate, runs: seed {seed}'s curve is not whole or names another stop, or it is not done")
    return adni / "stage350/exports" / f"{RUN.format(s=seed)}_step{step:05d}.npz", step, adni / "stage350/runs" / RUN.format(s=seed) / "report.json"


def join(adni, mock):
    import net350
    import score288

    adni, stops = Path(adni), score288.stops_of(score288.curves_of(adni))
    ids, parts, used = P.export_of(adni / P.R_STOP.format(s=42, k=P.R_STOPS[42] // 1000))[1], [], {}
    for n, seed in enumerate(SEEDS):
        if mock:
            old, k = MOCK[n]
            path, step, _ = one_network(adni, old, stops)
            if k:
                path, step = path.with_name(f"{RUN.format(s=old)}_step{k}k.npz"), 1000 * k
            seed = old
        else:
            path, step, report = one_network(adni, seed, stops)
            wrong = net350.other_command(adni / "runs" / RUN.format(s=42) / "report.json", report)
            if wrong or json.loads(report.read_text())["args"]["seed"] != str(seed):
                raise SystemExit(f"gate, runs: seed {seed} was trained by another command: {wrong}")
        code, theirs, meta = P.export_of(path)
        if meta["step"] != step or RUN.format(s=seed) + "_" not in meta["run"] or code["train"].shape[2] != 32:
            raise SystemExit(f"gate, runs: {path.name} records step {meta['step']}, run {meta['run']}")
        parts.append((path.name, code, theirs))
        used[str(n)] = {"seed": seed, "step": step}
    folder = home(adni, mock) / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    code = P.side_by_side(parts, ids)
    three = P.export_of(adni / "stage317/codes/S3_s0.npz")[0]
    if any(not np.array_equal(code[s][:, :, :96], three[s]) for s in P.SPLITS):
        raise SystemExit("the first three networks are not stage 317's three")
    if len({p[1]["train"].tobytes() for p in parts}) != 16:
        raise SystemExit("two of the sixteen codes are the same")
    P.save(folder, f"{W}_s0", code, ids, {"parts": [32] * 16, "networks": used, "mock": mock})
    print(f"JOINED {len(parts)} networks{' (MOCK)' if mock else ''}, {code['train'].shape[2]} numbers, {len(ids['train'])} training people; seed at step: "
          + ", ".join(f"{v['seed']} at {v['step']}" for v in used.values()), flush=True)


def codes_of(adni, mock):
    adni = Path(adni)
    all16, out = home(adni, mock) / "joined" / f"{W}_s0.npz", {"image_s0": (adni / "stage317/codes/image_s0.npz", None, [])}
    for s in P.SEEDS:
        out[f"{ER}_s{s}"] = (adni / "stage305/joined" / f"{ER}_s{s}.npz", None, [32] * 16)
        out[f"{RS}_s{s}"] = (adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), None, [32] * 16)
        for n in (1, 2):
            out[f"S{n}_s{s}"] = (adni / "stage317/codes" / f"S{n}_s{s}.npz", None, [32] * n)
    out["S3_s0"] = (adni / "stage317/codes/S3_s0.npz", None, [32] * 3)
    out[f"{W}_s0"] = (all16, None, [32] * 16)
    for label, nets in ladder().items():
        out[label] = (all16, [32 * i + j for i in nets for j in range(32)], [32] * len(nets))
    return out


class Reader(Q.Reader):
    """Stage 317's reader on these codes; its finished reads are kept in this stage's folder."""

    def __init__(self, a):
        Q.codes_of = lambda adni: codes_of(adni, a.mock)
        super().__init__(a)
        self.folder = home(a.adni, a.mock) / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in Q.share_out(reader.codes, parts)[part]:
        print(f"  {label}: {'read' if reader.read(label)[1] else 'kept'}", flush=True)
    print("READ", a.part, flush=True)


def score(out, a):
    import core281 as C
    import width

    reader, late = Reader(a), 0
    res = {"r2h": {}, "r2": {}, "boot": {}}
    for label in reader.codes:
        got, new = reader.read(label)
        late += new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
    m, image, nets = len(reader.names), res["r2"]["image_s0"], ladder()
    P.DIFFS = DIFFS
    meta = json.loads(str(np.load(reader.codes[f"{W}_s0"][0])["meta"]))
    report = {"mock": a.mock, "networks": meta["networks"], "people": reader.people, "names": reader.names, "tables": {}}
    for t, table in enumerate(P.TABLES):
        c = np.arange(t * m, (t + 1) * m)
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= width.READABLE)
        sets = {"all": readable, **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        sides = {k: v for k, v in res["r2h"].items() if k not in nets and k != "image_s0"}
        block, each = P.summarise({"r2h": sides, "boot": res["boot"]}, tuple(NAMES), c, sets)
        point = lambda lab: np.mean([res["r2h"][lab][v]["kernel"][c][readable] for v in C.VIEWS])
        boots = lambda lab: np.mean([res["boot"][(lab, v)][:, c][:, readable].mean(1) for v in C.VIEWS], axis=0)
        copies = {lab: (point(lab), boots(lab)) for lab in (*(f"{ER}_s{s}" for s in P.SEEDS), f"{W}_s0")}
        own = copies.pop(f"{W}_s0")
        minus = lambda x: P.interval(x[0] - own[0], x[1] - own[1])
        steps = {}
        for n in (1, 2, 4, 8, 15):
            labs = [x for x in nets if x.startswith(f"K{n:02d}")]
            points = [float(point(x)) for x in labs]
            steps[n] = {**P.interval(np.mean(points), np.mean([boots(x) for x in labs], axis=0)), "each": points}
        steps[16] = {**P.interval(*own), "each": [float(own[0])]}
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each, "networks": steps, "copies": {k: minus(v) for k, v in copies.items()},
                                   "average copy": minus((np.mean([v[0] for v in copies.values()]), np.mean([v[1] for v in copies.values()], axis=0)))}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({late} codes read here, {len(reader.codes) - late} before)", flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------


def gates(sc):
    bad = [f"{NAMES[side]}, {t}: {sc['tables'][t]['sides']['all']['M'][side]['point']:.6f}, wanted {m:.6f}" for side, tables in GATE.items() for t, m in tables.items()
           if not abs(sc["tables"][t]["sides"]["all"]["M"][side]["point"] - m) <= Q.TOL]
    bad += [f"{t}: {len(sc['tables'][t]['readable'])} readable measures, wanted {n}" for t, n in Q.READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    if not sc["mock"] and [v["seed"] for v in sc["networks"].values()] != list(SEEDS):
        bad.append(f"the sixteen are {[v['seed'] for v in sc['networks'].values()]}")
    return bad


def rules(path, summary=None):
    sc, show = json.loads(Path(path).read_text()), P.fmt
    bad = gates(sc)
    lines = ["== Stage 350: are regions needed, or just more networks?"] + (["MOCK: a stand-in W16; nothing below says anything about the question"] if sc["mock"] else [])
    lines.append("gates, reading: " + ("pass" if not bad else "FAIL: " + "; ".join(bad)))
    if bad:
        lines.append("NOT READ: a gate fails")
    else:
        for t, title in (("whole", "192 measures (the main verdict)"), ("own", "37 own parts")):
            x = sc["tables"][t]
            d, average = x["sides"]["all"]["diffs"][f"{ER}-{W}"], x["average copy"]
            lines.append(f"{title}: ER minus W16 {show(d)}: {WORDS[Q.word(d)]}")
            lines.append(f"   with ER's plain average instead of its middle copy: {show(average)}: {'the same word' if Q.word(average) == Q.word(d) else 'ANOTHER WORD, ' + WORDS[Q.word(average)]}")
            lines.append("   ER's copies one by one: " + "; ".join(f"{k.split('_s')[1]}: {show(v)}" for k, v in x["copies"].items()))
        for t in P.TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t}, {g} ({block['measures']}): " + "; ".join(f"{NAMES[k]} {v['point']:.3f}" for k, v in block["M"].items()))
                lines += [f"     {NAMES[k.split('-')[0]]} minus {NAMES[k.split('-')[1]]}: {show(v)}" for k, v in block["diffs"].items()]
            lines.append(f"-- {t}, by number of networks joined (stage 317 continued three to sixteen: line {BEFORE[t][0]}, curve {BEFORE[t][1]})")
            lines += [f"     {n}: {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]; sets from {min(v['each']):.3f} to {max(v['each']):.3f}" for n, v in sc["tables"][t]["networks"].items()]
        lines.append("-- seed at its stopping step: " + ", ".join(f"{v['seed']} at {v['step']}" for v in sc["networks"].values()))
        lines.append(f"   stopped at the last step: {sum(v['step'] == 20000 for v in sc['networks'].values())} of 16")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return int(bool(bad))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("join", "read", "score", "rules"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--part", default="0/1")
    p.add_argument("--mock", action="store_true")
    for name in ("--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    a.adni = a.paths[-1]
    if a.what == "rules":
        return rules(a.paths[0], a.summary)
    if a.what == "join":
        join(a.adni, a.mock)
    else:
        read(a) if a.what == "read" else score(a.paths[0], a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
