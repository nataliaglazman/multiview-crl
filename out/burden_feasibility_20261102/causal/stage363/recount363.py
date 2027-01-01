"""Counts stage 363's rules again from score.json, with plain loops and none of the scorer's code.  python recount363.py score.json"""
import json
import sys

s = json.load(open(sys.argv[1]))
four = set(s["marker"]["before"]["group"])
narrow = lambda g: 1 <= len(g) <= 8  # noqa: E731


def right_regions(kind, j):
    rows = [j] if kind == "measures" else list(s["lobes"].values())[j]
    return {r for r in range(16) if any(s["right"][i][r] for i in rows)}


hold = cases = named = good = 0
chance = 0.0
count = {}
after = []
drop, bigger, every = 1 - s["marker"]["after"]["share"] / s["marker"]["before"]["share"], 0, 0
for kind in ("measures", "lobes"):
    m = s["known"]["as hard"][kind]
    count[kind] = [0, 0]
    for j, first, then, share in zip(m["of"], m["before"], m["after"], m["share after"]):
        every += 1
        bigger += 1 - share / s["known"]["as hard"]["part"] >= drop
        if not (len(four) - 1 <= len(first) <= len(four) + 1 and first):
            continue
        count[kind][0] += 1
        after.append(len(then))
        if narrow(then):
            continue
        count[kind][1] += 1
        mine = right_regions(kind, j)
        if kind == "measures":
            cases += 1
            hold += bool(mine & set(first))
        else:
            named += len(first)
            good += len(mine & set(first))
            chance += len(first) * len(mine) / 16
like, lost = (sum(c[i] for c in count.values()) for i in (0, 1))
part = {"measures": hold / cases if cases else None, "lobes": (good - chance) / named if named else None}
judged = {k: part[k] for k in part if count[k][1] >= 30}
bars = {"measures": (0.6, 0.8), "lobes": (0.1, 0.2)}
first_right = "too few to tell" if not judged else "no" if any(judged[k] < bars[k][0] for k in judged) else "yes" if all(judged[k] >= bars[k][1] for k in judged) else "unclear"
same = {k: sum(narrow(g) and 2 * len(four & set(g)) >= len(four | set(g)) for g in s["site part"][k]["groups"]) / len(s["site part"][k]["groups"]) for k in ("alone", "beside", "beside, shuffled")}
makes = same["alone"] > 0.05 or (same["beside"] > 0.05 and same["beside"] - same["beside, shuffled"] >= 0.05)
faint = sum(not narrow(g) for g in s["fainter"]["groups"]) / len(s["fainter"]["groups"])
top = max(lost / like, faint)
word = "the scanner could be why" if makes or first_right == "no" or top < 0.05 else "not the scanner" if first_right == "yes" and top >= 0.1 else "can't say"
print(f"like p-tau217 {count} -> lost {lost / like:.3f}; first place right when lost: {first_right} {part}")
print(f"like the place: {same}; can make it: {makes}; fainter lost {faint:.3f}")
print(f"loses as much ({drop:.2f}): {bigger / every:.3f}; ten regions or more after: {sum(n >= 10 for n in after) / like:.3f}")
print("THE WORD:", word)
