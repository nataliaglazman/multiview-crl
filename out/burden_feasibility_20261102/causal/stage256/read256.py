"""Re-reads stage 256's score.json without score256.py: rule R256 recomputed from the stored gains and intervals, every
gate's numbers, and the described comparisons, as tables. No subject ID may appear.

    python read256.py run/score.json
"""
import json
import re
import sys

text = open(sys.argv[1]).read()
r = json.loads(text)
assert not re.search(r"\d{3}_S_\d{3,5}", text), "a subject ID"
if "stopped" in r:
    sys.exit(f"STOPPED: {r['stopped']}")
G = ("MTL", "DGM", "VENT")
print("largest gate G2 difference", max(abs(a - b) for c in r["read_check"].values() for a, b in c.values()))
print("raw VENT", {k: round(v, 3) for k, v in r["vent_raw"].items()})
for t, recs in r["heads"].items():
    print(f"{t:20s} steps {sorted(x['step'] for x in recs)}, held-back loss {sum(x['loss'] for x in recs) / len(recs):.2f}, "
          f"match rate {min(x['top1'] for x in recs):.2f}-{max(x['top1'] for x in recs):.2f} (chance {recs[0]['chance']:.4f})")
print("\nreads" + " " * 27 + "".join(f"{g:>8s}" for g in G))
for t, v in r["reads"].items():
    print(f"{t:32s}" + "".join(f"{v[g]:8.3f}" for g in G))
won = {}
for g in ("MTL", "DGM"):
    clear = []
    for s, c in r["comparisons"].items():
        x = c[g]
        clear.append(all(x[k]["gain"] >= 0.03 and x[k]["interval"][0] > 0 for k in ("own", "t1")))
        print(f"{g} seed {s}: minus stage 218's code {x['own']['gain']:+.3f} [{x['own']['interval'][0]:+.3f}, {x['own']['interval'][1]:+.3f}]; "
              f"minus T1 {x['t1']['gain']:+.3f} [{x['t1']['interval'][0]:+.3f}, {x['t1']['interval'][1]:+.3f}] -> {clear[-1]}")
    won[g] = sum(clear)
mine = "; ".join(f"{g} {'kept' if k >= 2 else 'not kept'} ({k} of 3 seeds)" for g, k in won.items())
print(f"R256 recomputed: {mine}; the report says: {r['verdict']}; same: {mine == r['verdict']}")
for name, per in r["described"].items():
    for g in G:
        gains = [per[s][g] for s in per]
        up = sum(x["gain"] >= 0.03 and x["interval"][0] > 0 for x in gains)
        down = sum(x["gain"] <= -0.03 and x["interval"][1] < 0 for x in gains)
        print(f"{name}, {g}: " + ", ".join(f"{x['gain']:+.3f}" for x in gains) + f" ({up} up, {down} down by .03)")
