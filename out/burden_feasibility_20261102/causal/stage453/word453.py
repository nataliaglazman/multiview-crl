"""Stage 453: part C's word (RULES_C.md) and its ranges over parcels, from result.json.   python word453.py result.json | --self-test"""
import json
import sys


def word(whole, left, share):
    if left >= whole / 2 and share < .5:
        return "PERSONAL DETAIL"
    if left < whole / 3 and share >= .5:
        return "MOSTLY SHARED"
    return "BETWEEN, can't tell"


if sys.argv[1] == "--self-test":
    assert [word(*x) for x in ((.83, .53, .34), (.88, .23, .83), (.8, .5, .6), (.8, .2, .4), (.8, .4, .49), (.9, .3, .5), (.8, .35, .3))] == ["PERSONAL DETAIL", "MOSTLY SHARED"] + ["BETWEEN, can't tell"] * 2 + ["PERSONAL DETAIL"] + ["BETWEEN, can't tell"] * 2
    print("self-test passes")
    raise SystemExit
c = json.load(open(sys.argv[1]))["C"]
hit, told = c["found, T1 to FLAIR"], c["told by the other 15"]
span = lambda d: f"parcels {min(d.values()):.3f} ({min(d, key=d.get)}) to {max(d.values()):.3f} ({max(d, key=d.get)})"
print("C:", word(hit["whole"]["mean"][0], hit["outside"]["mean"][0], told["outside"]["mean"]))
for k, v in hit.items():
    print(f"  {k}: {v['mean'][0]:.3f} [{v['mean'][1]:.3f}, {v['mean'][2]:.3f}], {span(v['per parcel'])}")
for k, v in told.items():
    print(f"  told, {k}: {v['mean']:.3f}, {span(v['per parcel'])}; leftover over whole {hit[k]['mean'][0] / hit['whole']['mean'][0]:.2f}")
