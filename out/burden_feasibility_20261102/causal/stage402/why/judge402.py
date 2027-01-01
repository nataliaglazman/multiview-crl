"""Applies RULES.md to the simulation and to one seed's ADNI checks. Group results only.  python judge402.py SEED"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "stage401")]
ARMS = ("plain", "detail")


def simulation(folder):
    """Per version: scores of the weaker scan, runs x (2, 4, 6 voxels, brain, ventricle), per method."""
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        out.setdefault(r["variant"], []).append(r)
    res = {}
    for name, runs in out.items():
        low = {a: np.array([np.min(r["arms"][a]["r2"], 0) for r in runs]) for a in ARMS}
        lead, broad = low["detail"] - low["plain"], (low["detail"] - low["plain"])[:, 3:].mean(1)
        gains = [(r["nothing"]["new"] - r["arms"]["detail"]["local"]["new"]) / (r["nothing"]["train"] - r["arms"]["detail"]["local"]["train"]) for r in runs]
        res[name] = dict(runs=len(runs), plain=low["plain"].mean(0), local=low["detail"].mean(0), lead=lead.mean(0), broad=float(broad.mean()),
                         broad_runs=int((broad <= -0.05).sum()), damage=bool(broad.mean() <= -0.05 and (broad <= -0.05).sum() >= 5),
                         shared=float(np.mean([r["shared"]["new"] for r in runs])), held=float(np.mean([r["held"]["new"] for r in runs])),
                         ratio=float(np.mean(gains)), unit_r=[float(np.mean([r["arms"][a]["unit_r"]["new"] for r in runs])) for a in ARMS])
    base = res["base"]["lead"][0]
    for v in res.values():
        v["of_base"] = float(v["lead"][0] / base)
        v["gain"] = "breaks" if v["of_base"] <= 1 / 3 else "dents" if v["of_base"] <= 2 / 3 else "keeps"
    return res


def words(x, low, high, names):
    return names[0] if x <= low else names[2] if x >= high else names[1]


def matters(better, other):
    return bool(better >= 1.25 * other and better - other >= 0.02)


def main():
    seed = int(sys.argv[1])
    sim = simulation(HERE / "sim")
    print("SIMULATION (weaker scan, mean of the runs)")
    print("version  runs | 2-voxel plain local lead (of base) | 4, 6 lead | broad plain local diff (runs) | agreement of answers | held by 12 | new/training gain")
    for k, v in sim.items():
        print(f"{k:8} {v['runs']} | {v['plain'][0]:.3f} {v['local'][0]:.3f} {v['lead'][0]:+.3f} ({v['of_base']:.2f}, {v['gain']}) | {v['lead'][1]:+.3f} {v['lead'][2]:+.3f} | "
              f"{v['plain'][3:].mean():.3f} {v['local'][3:].mean():.3f} {v['broad']:+.3f} ({v['broad_runs']}{', damage' if v['damage'] else ''}) | {v['shared']:.3f} | {v['held']:.3f} | {v['ratio']:.2f}")
    g = json.loads((HERE / f"s{seed}/gpu.json").read_text())
    print(f"\nADNI, seed {seed}. Gates: answers {g['gate_answers']['passed']}, codes {g['gate_codes']['passed']}, held-out loss {g['gate_heldout_loss']['passed']}")
    s = g["shared"]["new"]
    print(f"1  agreement in new people {s[-1]:.3f} (1 mm {s[0]:.3f}, 2 mm {s[1]:.3f}): {words(s[-1], .10, .25, ('hardly', 'weakly', 'clearly'))}; on the people the places were chosen on {g['shared']['train_chosen_on'][-1]:.3f}")
    t, a = g["thirds"], g["at_2mm"]
    print(f"1a best aligned third {t['best'][-1]:.3f} (median {t['median_mm'][0]:.2f} mm), worst {t['worst'][-1]:.3f} ({t['median_mm'][2]:.2f} mm): alignment matters {matters(t['best'][-1], t['worst'][-1])}")
    x, y = a["aligned_2mm_in_6mm"]["new"][-1], a["stored_2mm_in_6mm"]["new"][-1]
    print(f"1b at 2 mm: aligned {x:.3f}, stored {y:.3f}: alignment matters {matters(x, y)}")
    h = np.mean([g["held"][f"{v}_512"][0] for v in ("T1", "FLAIR")])
    print(f"2  best 512 directions hold {h:.3f} of new people's answers: {words(h, 1 / 3, 2 / 3, ('too many', 'between', 'they fit'))}")
    q = g["local_task"]["ratio"]
    print(f"4  gain on new / training people {q:.3f} (gains {g['local_task']['gain']['new'][0]:+.3f}, {np.mean(g['local_task']['gain']['train']):+.3f}): "
          f"{words(q, 1 / 3, 2 / 3, ('mostly by heart', 'between', 'mostly general'))}; moved scans {g['local_task_moved']['ratio']:.3f}")
    print("7  gradients", {k: {n: round(z, 3) for n, z in v.items()} for k, v in g["gradients"].items()})
    f = HERE / f"s{seed}/read.json"
    if f.exists():
        r = json.loads(f.read_text())
        w = r["whole"]
        steps = sorted(w["when"], key=int)
        P, L = f"plain_{steps[-1]}", f"local_{steps[-1]}"
        plain, ans = w["r2"][P], w["r2"]["answers"]
        print(f"   gate, plain's saved reading reproduced: {r['passed']} ({r['ref_gap']:.1e}); small, large: plain {plain[0]:.3f} {plain[1]:.3f}, local {w['r2'][L][0]:.3f} {w['r2'][L][1]:.3f}")
        print(f"3  the answers read {ans[0]:.3f} small, {ans[1]:.3f} large: {'they carry it' if ans[0] >= plain[0] else 'hardly' if ans[0] <= plain[0] / 2 else 'some'}")
        for k in ("plain + answers512 - plain + plain_other", "stack of plain and answers - stack of plain and plain_other", "stack of plain and answers512 - stack of plain and plain_other"):
            z = w["gaps"][k]["small"]
            print(f"   {k}: {z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}] adds {z[0] >= .01 and z[1] > 0}")
        z = w["when"]["4000"][0] if "4000" in w["when"] else float("nan")
        print(f"5  share of the final gap already there at step 4,000: {z:.2f}: {words(z, 1 / 3, 2 / 3, ('late', 'between', 'from the start'))}; all steps {[(k, round(w['when'][k][0], 2)) for k in steps]}")
        z = w["where"][0]
        print(f"6  the gap before the last layer as a share of the codes': {z:.2f}: {words(z, 1 / 3, 2 / 3, ('squeezed out of the 512 numbers', 'between', 'the network itself reads worse'))}")


if __name__ == "__main__":
    main()
