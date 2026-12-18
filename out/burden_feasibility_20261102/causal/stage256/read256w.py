"""Re-reads the re-read's score.json without reread256.py or core257.py: rule R256 under each reader and each group's
outcome recomputed from the stored gains, intervals, shifts and grid-end shares; the gates' numbers; the reads as a
table. No subject ID may appear.

    python read256w.py run_w/score.json
"""
import json
import re
import sys

MARGIN, NEED, GRID_END = 0.03, 2, 0.10
text = open(sys.argv[1]).read()
r = json.loads(text)
assert not re.search(r"\d{3}_S_\d{3,5}", text), "a subject ID"
if "stopped" in r:
    sys.exit(f"STOPPED: {r['stopped']}")
G = ("MTL", "DGM", "VENT")
print(f"people {r['people']}; O against the first job: ruled reads within {r['go']['ruled']:.1e}, described within "
      f"{r['go']['described']:.1e}, gains within {r['go']['gains']:.1e}; W held to O's settings within {r['gw']['max_diff']:.1e} "
      f"({r['gw']['sets']} representations, {r['gw']['box']}); W's gammas {r['reader W']['gammas']}")
print("\nreads, O -> W (share of W's fits at its grid's end)" + "".join(f"{g:>26s}" for g in G))
for s, x in r["sets"].items():
    cells = []
    for g in G:
        end = x["at the grid's end"][g]
        cells.append(f"{x['reads']['O'][g]:.3f} -> {x['reads']['W'][g]:.3f} ({'-' if end is None else format(end, '.2f')})")
    print(f"{s:24s}" + "".join(f"{c:>26s}" for c in cells))


def call(c, reader):
    gain, low, high = c[reader]
    return "above" if gain >= MARGIN and low > 0 else "below" if gain <= -MARGIN and high < 0 else "level"


mine = {}
for g in ("MTL", "DGM"):
    kept, clear_down, clear_up = {"O": 0, "W": 0}, 0, 0
    for s, c in r["comparisons"].items():
        own, t1 = c["own"][g], c["t1"][g]
        passed = {reader: call(own, reader) == "above" and call(t1, reader) == "above" for reader in ("O", "W")}
        for reader in ("O", "W"):
            kept[reader] += passed[reader]
        # a seed counts when its own pass changed: lost, any comparison that stopped clearing has a shift below zero;
        # gained, every comparison that started to clear has a shift above zero
        fell = [x["shift"][2] < 0 for x in (own, t1) if call(x, "O") == "above" and call(x, "W") != "above"]
        rose = [x["shift"][1] > 0 for x in (own, t1) if call(x, "O") != "above" and call(x, "W") == "above"]
        clear_down += passed["O"] and not passed["W"] and any(fell)
        clear_up += passed["W"] and not passed["O"] and all(rose)
        said = r["verdicts"][g]["seeds"][s]
        assert (said["O"], said["W"]) == (passed["O"], passed["W"]), (g, s, said, passed)
        print(f"{g} seed {s}: minus stage 218's code W {own['W'][0]:+.3f} [{own['W'][1]:+.3f}, {own['W'][2]:+.3f}] (O "
              f"{own['O'][0]:+.3f}, shift {own['shift'][0]:+.3f} [{own['shift'][1]:+.3f}, {own['shift'][2]:+.3f}]); minus T1 W "
              f"{t1['W'][0]:+.3f} [{t1['W'][1]:+.3f}, {t1['W'][2]:+.3f}] (O {t1['O'][0]:+.3f}, shift {t1['shift'][0]:+.3f} "
              f"[{t1['shift'][1]:+.3f}, {t1['shift'][2]:+.3f}])")
    was, now = kept["O"] >= NEED, kept["W"] >= NEED
    ends = r["verdicts"][g]["at the grid's end"]
    if any(x is not None and x > GRID_END for x in ends.values()):
        out = "grid-limited"
    elif was == now:
        out = "stands"
    else:
        out = "changes clearly" if (clear_up if now else clear_down) >= NEED else "changes at the margin"
    words = {k: f"{'kept' if v >= NEED else 'not kept'} ({v} of 3 seeds)" for k, v in kept.items()}
    mine[g] = (words["O"], words["W"], out)
    v = r["verdicts"][g]
    assert was == now or v["clear seeds"] == (clear_up if now else clear_down), (g, v["clear seeds"], clear_up, clear_down)
    print(f"R256 {g} recomputed: O {words['O']}, W {words['W']}: {out}; the report says: O {v['O']}, W {v['W']}: "
          f"{v['outcome']}; same: {mine[g] == (v['O'], v['W'], v['outcome'])}")
    print(f"   at the grid's end: " + ", ".join(f"{s} {'-' if x is None else format(x, '.2f')}" for s, x in ends.items()))
for name, per in r["described"].items():
    for g in G:
        print(f"{name}, {g}: " + " | ".join(
            f"{'s' + s + ' ' if s != '-' else ''}W {c[g]['W'][0]:+.3f} [{c[g]['W'][1]:+.3f}, {c[g]['W'][2]:+.3f}], O {c[g]['O'][0]:+.3f}"
            for s, c in per.items()))
print(f"\nthe report's verdict: {r['verdict']}\nwhat follows: {r['follows']}")
if not all(mine[g] == (r["verdicts"][g]["O"], r["verdicts"][g]["W"], r["verdicts"][g]["outcome"]) for g in mine):
    sys.exit("the recomputed verdict differs from the report's")
