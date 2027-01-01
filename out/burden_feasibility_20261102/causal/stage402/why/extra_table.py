"""The extra simulated versions as a table for NOTES.md, from sim_extra/ (and sim/ for reference).  python extra_table.py"""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge402 import simulation  # noqa: E402

GROUPS = (
    ("How much out of line is too much? (one difficulty alone, 1,500 steps)", (
        ("base", "nothing out of line"), ("pair08", "T1 and FLAIR out of line by .8 voxels (median)"), ("pair", "by 1.6 voxels"),
        ("people1", "people out of line by up to 1 voxel an axis"), ("people2", "by up to 2"), ("people", "by up to 3"))),
    ("Few people, or many steps?", (
        ("fewer", "1,121 people, 1,500 steps"), ("steps", "2,000 people, 20,000 steps"), ("passes", "1,121 people, 20,000 steps"))),
    ("Is moving in training only slower learning? (20,000 steps)", (
        ("steps", "no moves (the same runs as 2,000 people above)"), ("moves15_long", "moves up to 1.5 voxels and degrees"), ("moves3_long", "up to 3"))),
    ("Is the harm from 40 more signals a lack of room, or the weight?", (
        ("crowded", "12 numbers, weight 4"), ("crowded24", "24 numbers"), ("crowded48", "48 numbers"), ("crowded_w1", "12 numbers, weight 1"),
        ("crowded_w025", "12 numbers, weight .25"), ("crowded_split", "12 numbers for each task"), ("base_split", "the same without the extra signals"),
        ("base48", "48 numbers without the extra signals"))),
    ("All five difficulties, some taken away again (20,000 steps)", (
        ("all", "all five"), ("fix_pair", "T1 and FLAIR lined up"), ("fix_moves", "no moves"), ("fix_pair_moves", "both"),
        ("fix_people", "people lined up"), ("fix_pair_people", "T1, FLAIR and people lined up"))),
    ("Larger patches (3 and 6 voxels)", (
        ("big_all", "all five difficulties"), ("big_fix_pair", "T1 and FLAIR lined up"), ("big_base", "no difficulty"), ("big_pair", "T1 and FLAIR out of line"),
        ("big_people", "people out of line"), ("big_moves", "random moves"), ("big_crowded", "40 more signals"), ("big_errors", "all three position errors"),
        ("small_errors", "the same with 1 and 2 voxels"))),
)


def r(x):
    s = f"{abs(x):.2f}".lstrip("0") or "0"
    return ("-" if x <= -0.005 else "") + (s if s != ".00" else ".00")


def main():
    with tempfile.TemporaryDirectory() as both:  # one folder with every run, since simulation() compares with base
        for folder in ("sim", "sim_extra"):
            for f in (HERE / folder).glob("*.json"):
                (Path(both) / f.name).symlink_to(f)
        res = simulation(both)
    print("| Version | runs | 2 voxels, plain / local | 4 voxels | 6 voxels | brain and ventricle size | gain, new / training people |")
    print("|---|---:|---|---|---|---|---:|")
    for title, rows in GROUPS:
        there = [(k, n) for k, n in rows if k in res]
        if not there:
            continue
        print(f"| **{title}** | | | | | | |")
        for k, n in there:
            v = res[k]
            p, q = v["plain"], v["local"]
            print(f"| {n} | {v['runs']} | " + " | ".join(f"{r(p[i])} / {r(q[i])}" for i in range(3)) + f" | {r(p[3:].mean())} / {r(q[3:].mean())} | {v['ratio']:.2f} |")


if __name__ == "__main__":
    main()
