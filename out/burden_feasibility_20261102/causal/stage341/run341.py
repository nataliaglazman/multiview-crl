"""Stage 341: every training call, one after another, then the reads. Finished runs are skipped, broken ones go on from their saved state.

    python run341.py pilot|test [--dry]
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "stage332"
RUNS = Path("/data/natalia/synthetic_banks/stage341")
SETS = ("full", "disc10", "disc05", "disc02", "stripes10", "stripes05", "stripes02")
FILES = {"scenes332.py": "319820e12436", "train332.py": "7d5370a3a7e8", "read332.py": "e8d1dde8a35b"}


def calls(part):
    """(name of the folder, loss, set, seeds)"""
    if part == "pilot":
        return [("pilot_match_full", "match", "full", "101-103"), ("pilot_rebuild_full", "rebuild", "full", "101-103"), *((f"pilot_labels_{s}", "labels", s, "101") for s in SETS)]
    return [(f"{goal}_{s}", goal, s, seeds) for s in SETS for goal, seeds in (("labels", "1-3"), ("match", "1-10"), ("rebuild", "1-10"))]


def command(name, goal, scenes, seeds, steps):
    script = [HERE / "train341.py"] if goal == "rebuild" else [OLD / "train332.py", "--goal", goal, "--batches", "random"]
    return [sys.executable, *map(str, script), "--set", scenes, "--seeds", seeds, "--steps", str(steps), "--device", "cuda", "--out", str(RUNS / name)]


def finished(name, steps):
    f = RUNS / name / "run.json"
    return f.exists() and json.loads(f.read_text())["steps"] >= steps


def go(name, goal, scenes, seeds, steps=50_000):
    if finished(name, steps):
        print(name, "is done", flush=True)
        return
    t = time.time()
    subprocess.run(command(name, goal, scenes, seeds, steps), check=True)
    print(f"DONE {name} {time.time() - t:.0f} s", flush=True)


def read(name):
    out = RUNS / name / "reads.npz"
    if not out.exists() or out.stat().st_mtime < (RUNS / name / "run.npz").stat().st_mtime:
        subprocess.run([sys.executable, str(OLD / "read332.py"), str(RUNS / name), "--device", "cuda"], check=True)


if __name__ == "__main__":
    for f, sha in FILES.items():
        assert hashlib.sha256((OLD / f).read_bytes()).hexdigest().startswith(sha), f"{f} has changed"
    todo = calls(sys.argv[1])
    if "--dry" in sys.argv:
        for c in todo:
            print(" ".join(command(*c, 50_000)))
        sys.exit()
    if sys.argv[1] == "test":
        assert json.loads((HERE / "out/pilot.json").read_text())["passes"], "the pilot has not passed"
    for c in todo:
        go(*c)
        read(c[0])
    print("ALL DONE", flush=True)
