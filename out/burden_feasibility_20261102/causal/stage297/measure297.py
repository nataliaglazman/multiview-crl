"""Stage 297 (rules in causal/stage297/NOTES.md, written before any value of P or V was read). No training.

Reads what earlier stages stored and applies the rules; fits nothing.

    python causal/stage297/measure297.py            the table, rules M1-M4, and M5 for every dose file in doses/

Measures of an own part's strength (each the smaller of its two views), from stage 278's effect runs:
    E  total change (summed squared difference, mean over subjects)
    P  peak (largest change of one voxel, median over subjects)
    V  change per voxel, sqrt(E / N), N the extent in voxels
    R  supervised linear read of the own part from the raw scans (readable.py)
Outcome: how many codes hold the part (kernel read at .40 or more in both views), at the matched width and two units
wider, from the stored scores of stages 278 (main bank), 279 (S1) and 283 (H, L).
"""

import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C = S.parent
VIEWS = ("T1", "FLAIR")
HOLD = 0.40
STEP = 1.25
MEASURES = ("E", "P", "V", "R")
BANKS = {  # name: (effect file, readable file, scores file, matched group, wide group)
    "main": ("stage278/effect.json", "stage279/size/readable_main.json", "stage278/tally.json", "main8recipe", "main10"),
    "S1": ("stage279/gates/s1/effect.json", "stage279/gates/s1/readable.json", "stage279/scores.json", "s1_c8", "s1_c10"),
    "H": ("stage283/gates/h/effect.json", "stage283/gates/h/readable.json", "stage283/scores.json", "h_c9", "h_c11"),
    "L": ("stage283/gates/l/effect.json", "stage283/gates/l/readable.json", "stage283/scores.json", "l_c9", "l_c11"),
}
WEAK = (("S1", "sulcal"), ("L", "spot"))  # with burden (its smallest value over the banks) the three calibration points


def strength(cell):
    """E, P and V of one part from an effect file's cell; each the smaller of the two views."""
    return {
        "E": min(cell[v]["E"] for v in VIEWS),
        "P": min(cell[v]["peak"] for v in VIEWS),
        "V": min(float(np.sqrt(cell[v]["E"] / cell[v]["N"])) if cell[v]["N"] > 0 else 0.0 for v in VIEWS),
    }


def held(rows, index):
    """How many codes hold part ``index`` (read at HOLD or more in both views), of how many, and its mean read."""
    lower = [min(r[v]["r2"][index] for v in VIEWS) for r in rows]
    mean = float(np.mean([np.mean([r[v]["r2"][index] for v in VIEWS]) for r in rows]))
    return int(sum(x >= HOLD for x in lower)), len(rows), mean


def group(scores, name):
    rows = scores["rows"] if "rows" in scores else scores
    return [r for r in rows.values() if r["group"] == name]


def points():
    out = []
    for bank, (effect, readable, scores, matched, wide) in BANKS.items():
        effect = json.loads((C / effect).read_text())["parts"]
        readable = json.loads((C / readable).read_text())
        scores = json.loads((C / scores).read_text())
        rows_m, rows_w = group(scores, matched), group(scores, wide)
        names = rows_m[0]["names"]
        assert rows_w[0]["names"] == names and set(names) == set(effect) == set(readable["names"]), bank
        for index, part in enumerate(names):
            hm, nm, read_m = held(rows_m, index)
            hw, nw, read_w = held(rows_w, index)
            row = {"bank": bank, "part": part, **strength(effect[part]),
                   "R": float(readable["lower_view"][readable["names"].index(part)]),
                   "held_m": hm, "n_m": nm, "read_m": read_m, "held_w": hw, "n_w": nw, "read_w": read_w}
            out.append(row)
    return out


def calibration(rows, measure):
    """The three weak features' values: S1's sulcal, L's spot, burden (its smallest value over the banks)."""
    value = {(r["bank"], r["part"]): r[measure] for r in rows}
    return value[WEAK[0]], value[WEAK[1]], min(r[measure] for r in rows if r["part"] == "burden")


def step(low, high):
    if low <= 0:
        return "up" if high > 0 else "tied"
    ratio = high / low
    return "up" if ratio >= STEP else ("reversed" if ratio <= 1 / STEP else "tied")


def m1(rows, measure):
    s, l, b = calibration(rows, measure)
    steps = (step(s, l), step(l, b))
    word = "orders the weak features" if steps == ("up", "up") else ("reversed" if "reversed" in steps else "tied")
    return {"sulcal_S1": s, "spot_L": l, "burden": b, "steps": steps, "reading": word, "passes": steps == ("up", "up")}


def spearman(x, y):
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).statistic)


def m2(rows, measure):
    rho = spearman([r[measure] for r in rows], [r["held_m"] / r["n_m"] for r in rows])
    agree = {}
    for bank in BANKS:
        mine = [r for r in rows if r["bank"] == bank]
        weakest = min(mine, key=lambda r: r[measure])["part"]
        least = min(mine, key=lambda r: (r["held_m"] / r["n_m"], r["read_m"]))["part"]
        agree[bank] = {"smallest_value": weakest, "held_least": least, "agrees": weakest == least}
    return {"spearman": rho, "banks": agree, "agree": int(sum(a["agrees"] for a in agree.values()))}


def m3(rows, measure):
    limit = calibration(rows, measure)[1]
    alarms = [f"{r['bank']} {r['part']}" for r in rows
              if r["held_w"] == r["n_w"] and r[measure] <= limit and (r["bank"], r["part"]) != WEAK[1]]
    return {"limit": limit, "alarms": alarms, "passes": not alarms}


def cuts(rows, measure):
    s, l, b = calibration(rows, measure)
    return float(np.sqrt(s * l)), float(np.sqrt(l * b))


def zone(value, c1, c2):
    return "0-2 of ten" if value < c1 else ("3-7 of ten" if value < c2 else "8-10 of ten")


def doses():
    """Sulcal's strength at each dose: the stage's own runs (120 subjects), stage 279's sizing runs (60), and the
    two ends (S1's gate run at x 0.05 and the main bank at x 1, 120 subjects each)."""
    out = []
    files = [(p, "stage 297") for p in sorted((S / "doses").glob("sulcal_a*.json"))]
    files += [(p, "stage 279 sizing") for p in sorted((C / "stage279" / "size").glob("sulcal_a*.json"))]
    files += [(C / "stage279/gates/s1/effect.json", "S1's gate run"), (C / "stage278/effect.json", "main bank")]
    for path, source in files:
        report = json.loads(path.read_text())
        out.append({"dose": float(report["settings"]["amps"]["sulcal"]), "subjects": report["settings"]["subjects"],
                    "source": source, **strength(report["parts"]["sulcal"])})
    return sorted(out, key=lambda d: (d["dose"], -d["subjects"]))


def report():
    rows = points()
    rules = {m: {"M1": m1(rows, m), "M2": m2(rows, m), "M3": m3(rows, m)} for m in MEASURES}
    for m in MEASURES:
        r = rules[m]
        r["M4"] = ("orders what the recipe learns on the features we have" if r["M1"]["passes"] and r["M3"]["passes"]
                   else "ruled out")
    sweep = doses()
    for d in sweep:
        d["zone"] = {m: zone(d[m], *cuts(rows, m)) for m in ("E", "P", "V")}
    return {"points": rows, "rules": rules, "cuts": {m: cuts(rows, m) for m in ("E", "P", "V")}, "doses": sweep}


def show(rep):
    lines = ["Stage 297: strength measures against how often the codes hold each own part",
             "(E total change, P peak, V change per voxel, R supervised linear read; each the smaller view)", "",
             f"{'bank':5s} {'part':10s} {'E':>9s} {'P':>7s} {'V':>7s} {'R':>5s}   held matched   held with room   read m / w"]
    for r in rep["points"]:
        lines.append(f"{r['bank']:5s} {r['part']:10s} {r['E']:9.2f} {r['P']:7.3f} {r['V']:7.3f} {r['R']:5.2f}   "
                     f"{r['held_m']:2d} of {r['n_m']:2d}        {r['held_w']:2d} of {r['n_w']:2d}          "
                     f"{r['read_m']:.2f} / {r['read_w']:.2f}")
    lines.append("")
    for m in MEASURES:
        r = rep["rules"][m]
        a = r["M1"]
        lines.append(f"{m}: M1 {a['reading']} (S1's sulcal {a['sulcal_S1']:.3g}, L's spot {a['spot_L']:.3g}, burden "
                     f"{a['burden']:.3g}; steps {a['steps'][0]}, {a['steps'][1]})")
        b = r["M2"]
        lines.append(f"   M2 Spearman {b['spearman']:+.2f} over {len(rep['points'])} points; smallest value is the part held "
                     f"least in {b['agree']} of {len(BANKS)} banks ("
                     + "; ".join(f"{k}: {v['smallest_value']} / {v['held_least']}" for k, v in b["banks"].items()) + ")")
        c = r["M3"]
        lines.append(f"   M3 {'passes' if c['passes'] else 'fails'}: {len(c['alarms'])} always-held parts at or below L's spot"
                     + (f" ({', '.join(c['alarms'])})" if c["alarms"] else ""))
        lines.append(f"   M4 {r['M4']}")
    lines += ["", "M5, sulcal's strength by dose and the zone each measure predicts at 10 units (held in ... codes)",
              "   cut points: " + "; ".join(f"{m} {a:.3g} and {b:.3g}" for m, (a, b) in rep["cuts"].items()),
              f"   {'dose':>6s} {'n':>4s} {'E':>8s} {'P':>7s} {'V':>7s}   E says        P says        V says        source"]
    for d in rep["doses"]:
        lines.append(f"   {d['dose']:6.3f} {d['subjects']:4d} {d['E']:8.2f} {d['P']:7.3f} {d['V']:7.3f}   "
                     f"{d['zone']['E']:13s} {d['zone']['P']:13s} {d['zone']['V']:13s} {d['source']}")
    return "\n".join(lines)


def main():
    rep = report()
    (S / "table.json").write_text(json.dumps(rep, indent=1) + "\n")
    text = show(rep)
    (S / "table.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
