"""Stage 192's rules (causal/stage192/NOTES.md, written 12 Dec about 22:07, before this code or any result): stages 177
and 181's 1 mm readings with all three contrastive seeds. Reads the rerun score.json files against stage 177 (A1)'s and
stage 181's, on the PC (aggregates only).

    python read192.py --v177 JSON --r181 JSON --old177 JSON --old181 JSON --inputs TXT [--summary TXT]
"""

import argparse
import json
from pathlib import Path

TOL = 0.001
SEEDS = [42, 1, 2]
SHA = {42: "c7ad31f66026", 1: "20271d2dbd85", 2: "6b5c8d7e350d"}  # the 1 mm exports (stage 157)
EXPORT = "adni_n4_192_codebatch_predict1_c20_20k_j6_s{s}.npz"
VIEWS = ("T1", "FLAIR")
VARIANTS = ("b_linear", "c_fold_repeats", "d_heldout", "e_same_visit")
SURVIVES, HALF, PER_SCAN, PER_SCAN_HI = 0.05, 0.5, 0.02, 0.05  # stage 181's rule V' (both_views.py)


def numbers(x, prefix=""):
    """Every number in a nested JSON object, by path."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(numbers(v, f"{prefix}/{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(numbers(v, f"{prefix}[{i}]"))
        return out
    if isinstance(x, (bool, int, float)):
        return {prefix: float(x)}
    return {}


def compare(new, old, tol=TOL):
    """The largest |new - old| over the numbers both hold at the same path; every path only one of them holds fails."""
    a, b = numbers(new), numbers(old)
    shared = sorted(set(a) & set(b))
    gaps = {k: abs(a[k] - b[k]) for k in shared}
    worst = max(gaps.items(), key=lambda kv: kv[1]) if gaps else ("", 0.0)
    unmatched = sorted(set(a) ^ set(b))
    ok = bool(shared) and worst[1] <= tol and not unmatched
    return {"n": len(shared), "worst": list(worst), "unmatched": unmatched[:5], "pass": ok}


def autoencoder_side(block):
    """Stage 177's V2 block at 1 mm without anything the contrastive seeds touch: the autoencoders' medians, per-seed
    values and check S."""
    out = {}
    for key, d in block.items():
        if key == "S":
            out["S"] = {lab: c for lab, c in d.items() if lab.startswith("ae")}
        elif isinstance(d, dict) and "autoencoder" in d:
            out[key] = {"autoencoder": d["autoencoder"]}
            if "per_seed" in d:
                out[key]["per_seed"] = d["per_seed"].get("autoencoder")
            if "n" in d:
                out[key]["n"] = d["n"]
    return out


def gate_seeds(v177, r181, inputs):
    sums = {}
    for line in inputs.splitlines():
        if line.strip():
            digest, name = line.split()
            sums[Path(name).name] = digest[:12]
    problems = []
    if v177.get("one_mm_seeds") != SEEDS:
        problems.append(f"stage 177's scorer used 1 mm seeds {v177.get('one_mm_seeds')}")
    if r181["A"].get("one_mm_seeds") != SEEDS:
        problems.append(f"stage 181's scorer used 1 mm seeds {r181['A'].get('one_mm_seeds')}")
    for s, want in SHA.items():
        got = sums.get(EXPORT.format(s=s))
        if got != want:
            problems.append(f"seed {s}'s 1 mm export is {got}, not {want}")
    return not problems, problems


def gate_replica(v177, r181, old177, old181):
    parts = {
        "177 V2 n": compare({"n": v177["V2"]["n"]}, {"n": old177["V2"]["n"]}),
        "177 V2 2mm": compare(v177["V2"]["2mm"], old177["V2"]["2mm"]),
        "177 V2 1mm autoencoders": compare(autoencoder_side(v177["V2"]["1mm"]), autoencoder_side(old177["V2"]["1mm"])),
        "181 A subjects": compare({k: r181["A"][k] for k in ("subjects", "train")},
                                  {k: old181["A"][k] for k in ("subjects", "train")}),
        "181 A 154": compare(r181["A"]["154"], old181["A"]["154"]),
        "181 B": compare(r181["B"], old181["B"]),
    }
    return all(p["pass"] for p in parts.values()), parts


def verdict_c(block):
    """Stage 177's rule C (verify.verdict_c), unchanged."""
    if any(not c["pass"] for c in block.get("S", {}).values()):
        return "not read (check S fails)"
    a = block["a_both_views"]["delta"]
    if a["lo"] <= 0:
        return "not confirmed"
    others = [block[f"{v}|{view}"]["delta"] for v in VARIANTS for view in VIEWS]
    if a["point"] >= 0.05 and all(d["point"] > 0 and d["lo"] > 0 for d in others):
        return "confirmed"
    return "partly"


def verdict_g(design):
    """Stage 181's rule V' thresholds (recross.verdict_v_prime), unchanged."""
    if not design["S_pass"]:
        return "not read (check S fails)"
    gs = design["G"]["both"]
    same = {ae: design["G"]["same"][ae]["point"] for ae in gs}
    if all(g["point"] >= SURVIVES and g["lo"] > 0 and g["point"] >= HALF * same[ae] for ae, g in gs.items()):
        return "survives"
    if all(g["point"] <= PER_SCAN and g["hi"] <= PER_SCAN_HI for g in gs.values()):
        return "per scan only"
    return "partly"


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def per_seed(xs):
    return ", ".join(f"{x:.3f}" for x in xs)


def rules(v177, r181, old177, old181, inputs):
    v = {}
    lines = ["== Stage 192: stages 177 and 181's 1 mm readings with three contrastive seeds"]
    ok_s, problems = gate_seeds(v177, r181, inputs)
    v["gate_seeds"] = ok_s
    lines.append(f"   gate seeds: {'passes' if ok_s else 'FAILS: ' + '; '.join(problems)}")
    ok_r, parts = gate_replica(v177, r181, old177, old181)
    v["gate_replica"] = ok_r
    lines.append(f"   gate replica (within {TOL}): {'passes' if ok_r else 'FAILS'}")
    for name, p in parts.items():
        lines.append(f"     {name:<26} {p['n']:>5} numbers, largest gap {p['worst'][1]:.2e}"
                     + (f" at {p['worst'][0]}" if p["worst"][1] > TOL else "")
                     + (f"; unmatched {p['unmatched']}" if p["unmatched"] else ""))
    block = v177["V2"]["1mm"]
    design = r181["A"]["157"]["1mm"]
    if ok_s and ok_r:
        v["C1"], v["G1"] = verdict_c(block), verdict_g(design)
    else:
        v["C1"] = v["G1"] = "not read (a gate fails)"
    a, a_old = block["a_both_views"], old177["V2"]["1mm"]["a_both_views"]
    lines.append(f"   C1 (CLAIMS A4; stage 177's rule C at 1 mm): {v['C1'].upper()}")
    lines.append(f"     both views: contrastive {a['contrastive']:.3f} vs autoencoder {a['autoencoder']:.3f}, "
                 f"Δ {fmt(a['delta'])} (two seeds: {fmt(a_old['delta'])})")
    lines.append(f"     per seed: contrastive {per_seed(a['per_seed']['contrastive'])} (seeds {SEEDS}); "
                 f"autoencoders {per_seed(a['per_seed']['autoencoder'])}")
    for key in [f"{x}|{view}" for x in VARIANTS for view in VIEWS]:
        d, o = block[key], old177["V2"]["1mm"][key]
        lines.append(f"     {key:<22} Δ {fmt(d['delta'])} (two seeds {fmt(o['delta'])})")
    for lab, c in block.get("S", {}).items():
        lines.append(f"     check S {lab:<14} {'passes' if c['pass'] else 'FAILS'}")
    lines.append(f"   G1 (CLAIMS A3e; stage 181's V' thresholds on the 1 mm gap): {v['G1'].upper()}")
    for res in ("1mm", "2mm"):
        d, o = r181["A"]["157"][res], old181["A"]["157"][res]
        for ae, g in d["G"]["both"].items():
            held = d["G_heldout"]["both"][ae]
            held = held["point"] if isinstance(held, dict) else held
            lines.append(f"     {res} both scans, {ae}: G {fmt(g)} (same view {d['G']['same'][ae]['point']:.3f}; held-out "
                         f"{held:.3f}); two targets {fmt(o['G']['both'][ae])}"
                         + ("" if res == "1mm" else " (described)"))
        lines.append(f"     {res} check S: {'passes' if d['S_pass'] else 'FAILS'}")
    text = "\n".join(lines) + "\n"
    return v, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("v177", "r181", "old177", "old181", "inputs"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--summary")
    a = ap.parse_args()
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    v, text = rules(load(a.v177), load(a.r181), load(a.old177), load(a.old181), Path(a.inputs).read_text())
    print(text, end="")
    if a.summary:
        Path(a.summary).write_text(text)
        Path(a.summary).with_suffix(".json").write_text(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
