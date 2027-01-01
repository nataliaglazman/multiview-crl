"""Stage 334: the report's main numbers worked out again from its per-measure values, copies and curves, without the scorer's code, and
against stage 333's report. Written before the results.   python recount334.py score.json ../stage333/score.json"""
import json
import statistics as st
import sys

new, old = (json.load(open(f)) for f in sys.argv[1:3])
ARMS = {"R": "C512", "S": "S512", "H": "H512", "Z": "Z512", "R1": "F512"}
ENDS = {"at step 20,000": "at20", "where training stops": ""}
TABLES, SEEDS = ("whole", "own"), ("42", "1", "2")
bad, n = [], 0


def same(what, a, b, tol=1e-9):
    global n
    n += 1
    if not abs(a - b) <= tol:
        bad.append(f"{what}: {a:.6f} against {b:.6f}")


m, copies = {}, {}
for t in TABLES:
    block = new["tables"][t]
    for arm, side in ARMS.items():
        for end in ENDS.values():
            values = [block["per_measure"][side + end][j] for j in block["readable"]]
            m[arm, t, end] = sum(values) / len(values)
            got = block["sides"]["all"]["M"][side + end]
            same(f"M {arm} {t} {end}", m[arm, t, end], got["point"])
            for s in SEEDS:
                copies[arm, t, end, s] = got["seeds"][f"{side}{end}_s{s}"]
            if arm in ("R", "S", "R1"):
                was = old["tables"][t]["sides"]["all"]["M"][side + end]
                same(f"stage 333's M {arm} {t} {end}", got["point"], was["point"])
                for s in SEEDS:
                    same(f"stage 333's copy {arm} {t} {end} {s}", got["seeds"][f"{side}{end}_s{s}"], was["seeds"][f"{side}{end}_s{s}"])
print("mean of both tables, by size of shift:")
for when, end in ENDS.items():
    print(f"  {when}: " + ", ".join(f"{arm} {sum(m[arm, t, end] for t in TABLES) / 2:.4f}" for arm in ARMS))
for pair, whens in new["against"].items():
    x, y = pair.split("-")
    for when, d in whens.items():
        end = ENDS[when]
        same(f"{pair} {when}", sum(m[x, t, end] - m[y, t, end] for t in TABLES) / 2, d["point"])
        for s in SEEDS:
            same(f"{pair} {when} seed {s}", sum(copies[x, t, end, s] - copies[y, t, end, s] for t in TABLES) / 2, d["copies"][s])
for when, share in (("at step 20,000", "at step 20,000"), ("where training stops", "where training stops")):  # the same people and copies are drawn again as in stage 333
    for k in ("point", "lo", "hi"):
        same(f"stage 333's S-R {when} {k}", new["against"]["S-R"][when][k], old["shares"][share]["moves"][k])
drops = {side: st.median(r["own"]["drop"] for r in rows.values()) for side, rows in new["memorisation"].items()}
for side, rows in old["memorisation"].items():
    same(f"stage 333's drop of {side}", drops[side], st.median(r["own"]["drop"] for r in rows.values()), 1e-6)
    same(f"stage 333's agreement of {side}", new["agreement"]["sides"][side]["kernel"]["a"]["median"], old["agreement"]["sides"][side]["kernel"]["a"]["median"], 1e-6)
for rows in new["memorisation"].values():
    for r in rows.values():
        same("a drop", r["own"]["train"] - r["own"]["new"], r["own"]["drop"])
for k, c in new["curves"].items():
    losses = [(r["heldout_loss"], r["step"]) for r in c["curve"] if r["step"]]
    same(f"stop of {k}", min(losses)[1], new["stops"][k])
for x in "HZ":
    d, e = (new["against"][f"{x}-S"][w] for w in ENDS)
    word = "better" if d["lo"] > 0 else "worse" if d["hi"] < 0 else "no clear difference"
    more = [drops[f"{x}512{end}"] - drops[f"S512{end}"] for end in ENDS.values()]
    print(f"{x} against S: {word} ({d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]); where training stops {e['point']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]; median drop above S's: {more[0]:+.3f} at step 20,000, {more[1]:+.3f} at the stop")
print(f"{n} numbers worked out again:", "all equal" if not bad else "; ".join(bad[:12]))
sys.exit(bool(bad))
