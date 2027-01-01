"""Stage 359 (rules in causal/stage359/NOTES.md, written before this code or any result): does TwoNN read more dimensions at 1 mm than at 2 mm? Nothing is trained.
Everything that reads a code is stage 357's (score357.py), imported unchanged. Group results only: no subject ID, no per-person value.

  python score359.py files --adni DIR              # every code file is the named one (cluster)
  python score359.py read OUT.json --adni DIR      # cluster
  python score359.py rule OUT.json [--out TXT]     # the words
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import score357 as Z

FINE = json.loads((Path(__file__).resolve().parents[1] / "stage328" / "codes328.json").read_text())  # stage 328's own list of the 1 mm codes
WIDTHS, RUNS = (64, 128, 256, 512), Z.RUNS
CON = {512: "R1", 256: "R256", 128: "R128", 64: "R64"}
AUTO = {w: (f"P{w}" if w < 512 else "P1", f"P{w}t" if w < 512 else "P1t") for w in WIDTHS}  # at its best step; trained as long as the contrastive code
KINDS = [CON[w] for w in WIDTHS] + [k for w in WIDTHS for k in AUTO[w]]
KEYS, GATE, D_CUT, G_CUT = ("t_m", "t_1", "t_2"), 1e-6, 2.0, 3.0


def coarse():
    return {f"C{w}": Z.files_347()[f"C{w}"] for w in WIDTHS}


# --- the words -------------------------------------------------------------------------------------------------------


def rule_d(fine, two):
    """(D, word) of {width: three seeds} at 1 mm and at 2 mm."""
    mean = lambda x: float(np.mean([v for w in WIDTHS for v in x[w]]))
    d, up = mean(fine) - mean(two), [Z.median(fine[w]) - Z.median(two[w]) for w in WIDTHS]
    if d >= D_CUT and min(up) > 0:
        return d, "more at 1 mm"
    if d <= -D_CUT and max(up) < 0:
        return d, "fewer at 1 mm"
    return d, "same" if abs(d) < D_CUT else "unclear"


def rule_g(x):
    g = float(np.mean([*x[256], *x[512]]) - np.mean([*x[64], *x[128]]))
    return g, "keeps growing" if g >= G_CUT else "falls" if g <= -G_CUT else "does not grow after 64 units"


# --- reading ---------------------------------------------------------------------------------------------------------


def held_ids(ids, keep):
    return [i for i in np.concatenate([ids["val"], ids["test"]]) if i in keep]


def read(out, adni):
    adni = Path(adni)
    keep = Z.X.AP.same_visit_subjects(adni / Z.X.MANIFEST, adni / Z.X.ANCHORS)
    saved = json.loads((adni / "stage357" / "twonn.json").read_text())["codes"]
    z, first = Z.load(adni / Z.MORE["O512"]["42"]["file"], keep, None)
    out_rows = Z.twins(z)
    if z.shape[1] != Z.HELD or len(out_rows) != Z.TWINS:
        raise SystemExit(f"GATE FAILS, nothing is read: {z.shape[1]} kept held-out people, {len(out_rows)} near-twins left out")
    nearest = Z.D.neighbours((z[0] + z[1]) / 2)[0]
    order = held_ids(first, keep)
    rows = np.setdiff1d(np.arange(Z.HELD), out_rows)
    people, pairs = [order[i] for i in rows], [(order[i], order[nearest[i]]) for i in out_rows]
    codes, gate, close = {}, {}, {}
    for kind, runs in coarse().items():
        for s in RUNS:
            z, _ = Z.load(adni / runs[s]["file"], keep, first)
            assert z.shape[2] == runs[s]["units"], (kind, s, "another width")
            codes.setdefault(kind, {})[s] = r = Z.readings(z[:, rows])
            gate[f"{kind}_s{s}"] = max(abs(r[k] - saved[kind][s][k]) for k in KEYS)
            print(f"READ {kind} seed {s}", flush=True)
    for kind in KINDS:
        for s in RUNS:
            v = FINE[kind][s]
            z, ids = Z.load(adni / v["file"], keep, None)
            assert z.shape[2] == v["units"], (kind, s, "another width")
            where = {x: i for i, x in enumerate(held_ids(ids, keep))}
            gone = sum(x not in where for x in people)
            if gone:
                raise SystemExit(f"STOP: {gone} of the {len(people)} people are not held out in {kind}, seed {s}")
            codes.setdefault(kind, {})[s] = Z.readings(z[:, [where[x] for x in people]], paired=kind[0] == "R")
            if kind[0] == "R":
                nn, r1, r2 = Z.D.neighbours((z[0] + z[1]) / 2)
                near = lambda a, b: a in where and b in where and nn[where[a]] == where[b] and r2[where[a]] / r1[where[a]] >= Z.D.CLOSE
                close[f"{kind}_s{s}"] = {"of the three pairs": sum(bool(near(a, b) or near(b, a)) for a, b in pairs), "people with a near-twin": int((r2 / r1 >= Z.D.CLOSE).sum())}
            print(f"READ {kind} seed {s}", flush=True)
    Path(out).write_text(json.dumps({"people": len(people), "gate": gate, "codes": codes, "near-twins": close}, indent=1))
    print("TWONN READ", len(gate), "codes in the gate, largest difference", f"{max(max(gate.values()), 1e-12):.1e}", flush=True)


def lines_of(d):
    """(did the gate pass, the lines)."""
    ok = len(d["gate"]) == 12 and max(d["gate"].values()) <= GATE
    lines = [f"Gate: stage 357's twelve 2 mm codes read the same again; largest difference {max(max(d['gate'].values()), 1e-12):.1e}; {d['people']} people: " + ("PASSES" if ok else "FAILS, nothing is read")]
    if not ok:
        return ok, lines
    seeds = lambda kind, key: [d["codes"][kind][s][key] for s in RUNS]
    show = lambda v: f"{Z.median(v):6.2f} ({', '.join(f'{x:.2f}' for x in v)})"
    fine, two = ({w: seeds(k(w), "t_m") for w in WIDTHS} for k in (CON.get, lambda w: f"C{w}"))
    (diff, said), (g, grows) = rule_d(fine, two), rule_g(fine)
    lines.append("\nRULE D. Contrastive codes, t_m, 1 mm; 2 mm: median (seeds 42, 1, 2)")
    lines += [f"  {w:4d} units {show(fine[w])}; {show(two[w])}; medians {Z.median(fine[w]) - Z.median(two[w]):+.2f}" for w in WIDTHS]
    lines.append(f"  D = {diff:+.2f}: {said.upper()}")
    lines.append(f"\nRULE G. 1 mm, 256 and 512 units against 64 and 128: G = {g:+.2f}: {grows.upper()} (2 mm, known: {rule_g(two)[0]:+.2f})")
    lines.append("\nDescribed. t_1 and t_2, medians: contrastive 1 mm; contrastive 2 mm; autoencoder 1 mm at its best step; trained as long as the contrastive code")
    for k in ("t_1", "t_2"):
        lines += [f"  {k} {w:4d} units " + "; ".join(f"{Z.median(seeds(kind, k)):6.2f}" for kind in (CON[w], f"C{w}", *AUTO[w])) for w in WIDTHS]
    lines.append("\nThe three near-twin pairs in the 1 mm contrastive codes: pairs close there; people with a near-twin at all")
    lines += [f"  {k:8s} {v['of the three pairs']} of 3; {v['people with a near-twin']}" for k, v in d["near-twins"].items()]
    lines.append("\nEvery code (C 2 mm contrastive, R 1 mm contrastive, P 1 mm autoencoder at its best step, Pt trained as long; R1, P1 and P1t have 512 units): t_m; t_1; t_2; disagreement ratio; participation ratio of m, of the disagreement, of both scans side by side. The autoencoder's units are not paired, so its ratios of m and of the disagreement mean little")
    f = lambda r, k, n=2: f"{r[k]:.{n}f}" if k in r else "not read"
    lines += [f"  {kind:5s} seed {s:2s} {f(r, 't_m')}; {f(r, 't_1')}; {f(r, 't_2')}; {f(r, 'nu', 3)}; {f(r, 'pr_m')}; {f(r, 'pr_e')}; {f(r, 'pr_side')}" for kind, runs in d["codes"].items() for s, r in runs.items()]
    return ok, lines


def files_cmd(adni):
    every = [*coarse().values(), Z.MORE["O512"], *(FINE[k] for k in KINDS)]
    for runs in every:
        for v in (runs[s] for s in RUNS):
            if hashlib.sha256((Path(adni) / v["file"]).read_bytes()).hexdigest()[:12] != v["sha"]:
                raise SystemExit(f"{v['file']} is not the checked {v['sha']}")
    print("FILES", 3 * len(every), "code files are the named ones", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("files").add_argument("--adni", required=True)
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--adni", required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "files":
        files_cmd(a.adni)
    elif a.cmd == "read":
        read(a.out, a.adni)
    else:
        text = "\n".join(lines_of(json.loads(Path(a.result).read_text()))[1]) + "\n"
        if a.out:
            Path(a.out).write_text(text)
        print(text, end="")


if __name__ == "__main__":
    main()
