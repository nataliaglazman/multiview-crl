"""Stage 262's check R (post hoc; definitions in causal/stage262/NOTES.md "Check R", written 18 Dec 17:40 before this
code): stage 244's no-noise calibration redone without the near-twins. Synthetic, on the PC, from aggregates only.

  python recal262.py worlds OUT.json --type F --dims 20 25 30 35   # R2's worlds (held-out t_m only)
  python recal262.py check128 OUT.json                              # R1's check: 128-unit curves at 393 read people
  python recal262.py read BANK.json --worlds W.json... --check128 C.json [--summary TXT] [--json JSON]

Run with PYTHONPATH=<stage262>:. (it puts stages 244, 242 and 150 on the path itself).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path[:0] = [str(CAUSAL / "stage244"), str(CAUSAL / "stage242"), str(CAUSAL / "stage150")]
import noise244 as N  # noqa: E402
import read242 as R242  # noqa: E402

READ244 = CAUSAL / "stage244" / "run" / "read.json"
SCORE244 = CAUSAL / "stage244" / "run" / "score.json"
SIM244 = CAUSAL / "stage244" / "sim"
READABLE = (64, 128, 512, 1024)
CITED = (128, 512, 1024)
SEEDS = ("42", "1", "2")
TYPES = ("F", "H", "S")
NEW_DIMS = (20, 25, 30, 35)
OLD_DIMS = (10, 16)
N_READ_NEW = 393


def worlds(kind, dims, n_worlds=20, widths=READABLE):
    """noise244.worlds' loop for held-out t_m only: the same latents, RNG keys and draw order (the extra statistics it
    also computes use no random numbers, and widths have their own RNG keys, so dropping 32 changes nothing)."""
    ti = N.TYPES.index(kind)
    out = []
    for d in dims:
        for wi in range(n_worlds):
            law, sigma = N.CONDITIONS[wi % len(N.CONDITIONS)]
            c = N.T.latents(N.N, [N.T.SD] * d, law, np.random.default_rng([2440, ti, d, wi]))
            per = {}
            for units in widths:
                rng = np.random.default_rng([2441, units, ti, d, wi])
                tm = []
                for _ in range(N.SEEDS):
                    m, _ = N.matched(*N.views(kind, c, units, d, sigma, N.NU[units], rng), N.NU[units])
                    held = m[N.HELD]
                    tm.append(N.N242.twonn_rows(N.N242.distance_matrix(held), np.arange(N.N_READ)))
                per[str(units)] = tm
            out.append({"type": kind, "d": d, "world": wi, "law": law, "sigma": sigma, "t_m": per})
        print(f"{kind} D {d}: {n_worlds} worlds done", flush=True)
    return out


def old_worlds():
    """Stage 244's stored F, H and S worlds (D 10 and 16) in this script's form."""
    out = []
    for w in N.load(SIM244):
        if w["type"] in TYPES:
            out.append({"type": w["type"], "d": w["d"], "world": w["world"],
                        "t_m": {str(u): [s["t_m"] for s in w["widths"][str(u)]["seeds"]] for u in READABLE}})
    return out


def check128():
    """R1's check: stage 242's held-out no-noise curves at 128 units with 393 read people."""
    sys.path.insert(0, str(CAUSAL / "stage113"))
    import calibration as C113

    with mock.patch.object(C113.T, "N", C113.T.N_FIT + N_READ_NEW):
        return R242.held_calibration(128, 0.0, 10)


def invert(cal, t):
    """read242.invert; when it is None, says which side the reading is out on."""
    w = R242.invert(cal, t)
    if w is not None:
        return w
    tops = [max(c) for c in cal["curves"].values()]
    bottoms = [min(c) for c in cal["curves"].values()]
    if t > max(tops):
        return f"above {cal['dimensions'][-1]}"
    if t < min(bottoms):
        return f"below {cal['dimensions'][0]}"
    return "out of range"


def num(x):
    return isinstance(x, float)


def table(ws, held0):
    """posthoc244_w0_bias.py's table: per world and width the seed median of W_0 (None if any seed is out of range);
    per type and D the median over worlds, the count out, and the median over 128-1,024 units."""
    rows = {}
    for w in ws:
        per = {}
        for u in READABLE:
            reads = [R242.invert(held0[str(u)], t) for t in w["t_m"][str(u)]]
            per[u] = statistics.median(reads) if all(r is not None for r in reads) else None
        rows.setdefault((w["type"], w["d"]), []).append(per)
    out = {}
    for (kind, d), per_world in rows.items():
        meds, n_out = {}, 0
        for u in READABLE:
            vals = [p[u] for p in per_world if p[u] is not None]
            n_out += sum(p[u] is None for p in per_world)
            meds[u] = statistics.median(vals) if vals else None
        wide = [meds[u] for u in CITED if meds[u] is not None]
        out[(kind, d)] = {"per_width": meds, "cited": statistics.median(wide) if len(wide) == 3 else None,
                          "out": n_out, "worlds": len(per_world)}
    return out


def reading_d(tab, kind, target):
    """The D at which the type's median W_0 over 128-1,024 units equals target (linear between neighbouring D)."""
    pts = sorted((d, v["cited"]) for (k, d), v in tab.items() if k == kind and v["cited"] is not None)
    if not pts:
        return "unreadable"
    if target < pts[0][1]:
        return f"below {pts[0][0]}"
    for (d0, w0), (d1, w1) in zip(pts, pts[1:]):
        if w0 <= target <= w1 and w1 > w0:
            return d0 + (target - w0) * (d1 - d0) / (w1 - w0)
    return f"above {pts[-1][0]}"


def read(bank, world_paths, check_path, summary_path=None, json_path=None):
    res = json.loads(Path(bank).read_text())
    rd = json.loads(READ244.read_text())
    held0 = rd["calibrations"]["held0"]
    old_w0 = rd["noise_free"]
    out = {"r1": {}, "old": {}}
    lines = ["Stage 262, check R: stage 244's no-noise calibration without the near-twins (post hoc; definitions in "
             "causal/stage262/NOTES.md \"Check R\")", "",
             "R1, W_0 on stage 244's stored no-noise held-out curves (393 people, near-twins removed; was: 396 people):"]
    for u in READABLE:
        new = {s: invert(held0[str(u)], res["codes"][f"c{u}_s{s}"]["held_out"]["t_m_without"]) for s in SEEDS}
        old = {s: old_w0[str(u)]["w0"][s] for s in SEEDS}
        nums = [v for v in new.values() if num(v)]
        med = statistics.median(nums) if len(nums) == 3 else None
        out["r1"][u] = {"seeds": new, "median": med}
        out["old"][u] = statistics.median(old.values())
        lines.append(f"   {u:>5d} units: " + " / ".join(f"{v:.2f}" if num(v) else str(v) for v in new.values())
                     + f"; median {'-' if med is None else f'{med:.2f}'} (was {out['old'][u]:.2f})"
                     + ("  <- cited" if u in CITED else ""))
    cited = [out["r1"][u]["median"] for u in CITED]
    out["headline"] = statistics.median(cited) if all(c is not None for c in cited) else None
    out["headline_old"] = statistics.median(out["old"][u] for u in CITED)
    e512 = {s: invert(held0["512"], res["codes"][f"E512_s{s}"]["held_out"]["t_m_without"]) for s in SEEDS}
    out["e512"] = e512
    lines += [f"   W_0 over 128-1,024 units: {out['headline']:.2f} (was {out['headline_old']:.2f})"
              if out["headline"] is not None else "   W_0 over 128-1,024 units: unreadable",
              "   E512 (described, 512-unit curves): " + " / ".join(f"{v:.2f}" if num(v) else str(v)
                                                                    for v in e512.values())]
    cal393 = json.loads(Path(check_path).read_text())
    out["check128"] = {s: {"stored": out["r1"][128]["seeds"][s],
                           "n393": invert(cal393, res["codes"][f"c128_s{s}"]["held_out"]["t_m_without"])} for s in SEEDS}
    lines.append("R1 check, 128-unit curves at 393 read people: " + "; ".join(
        f"s{s} " + (f"{v['n393']:.2f}" if num(v["n393"]) else str(v["n393"])) + " against "
        + (f"{v['stored']:.2f}" if num(v["stored"]) else str(v["stored"])) for s, v in out["check128"].items()))
    ws = old_worlds()
    for p in world_paths:
        ws += json.loads(Path(p).read_text())["worlds"]
    tab = table(ws, held0)
    lines += ["", "R2, W_0 in stage 244's F, H and S worlds (median over worlds; 128-1,024 = median of the three widths):",
              "type   D |    64 |   128 |   512 |  1024 | 128-1024 | minus D | out"]
    for kind in TYPES:
        for d in sorted(d for k, d in tab if k == kind):
            v = tab[(kind, d)]
            cells = " | ".join("    -" if v["per_width"][u] is None else f"{v['per_width'][u]:5.2f}" for u in READABLE)
            tail = "        -" if v["cited"] is None else f"{v['cited']:8.2f} | {v['cited'] - d:+7.2f}"
            lines.append(f"{kind:4s} {d:3d} | {cells} | {tail} | {v['out']}")
    out["readings"] = {k: reading_d(tab, k, out["headline"]) for k in TYPES} if out["headline"] is not None else {}
    out["table"] = {f"{k}_{d}": v for (k, d), v in tab.items()}
    lines.append("")
    for k, r in out["readings"].items():
        lines.append(f"{k} reading (the D whose {k} worlds read ADNI's new W_0): " + (f"{r:.1f}" if num(r) else str(r))
                     + ("  <- the few-direction reading" if k == "F" else ""))
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(out, indent=1, default=str))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worlds")
    w.add_argument("out")
    w.add_argument("--type", required=True, choices=TYPES)
    w.add_argument("--dims", type=int, nargs="+", default=list(NEW_DIMS))
    w.add_argument("--worlds", type=int, default=20)
    c = sub.add_parser("check128")
    c.add_argument("out")
    r = sub.add_parser("read")
    r.add_argument("bank")
    r.add_argument("--worlds", nargs="+", required=True)
    r.add_argument("--check128", required=True)
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "worlds":
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists: refused")
        Path(a.out).write_text(json.dumps({"type": a.type, "worlds": worlds(a.type, a.dims, a.worlds)}) + "\n")
    elif a.cmd == "check128":
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists: refused")
        Path(a.out).write_text(json.dumps(check128()) + "\n")
    else:
        read(a.bank, a.worlds, a.check128, a.summary, a.json)


if __name__ == "__main__":
    main()
