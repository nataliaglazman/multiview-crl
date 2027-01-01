"""Stage 301 amendment 2's test (rules in NOTES.md): the old and new log cut, on the test runs' logs and on built ones."""

import importlib.util
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load("resume301_v1", HERE / "resume301_v1.py")
new = load("resume301_new", STAGE / "resume301.py")
work = HERE / "work"
shutil.rmtree(work, ignore_errors=True)
work.mkdir()
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


def run(module, text, step, tag):
    path = work / f"{tag}.log"
    path.write_bytes(text)
    result = module.cut(path, step)
    return path.read_bytes(), result


def step_lines(data):
    return [l for l in data.decode().splitlines() if new.STEP_LINE.match(l)]


# T1: the finished logs of the test runs, cut at the gates' saves: new == old, byte for byte
t1 = [(STAGE / "tests2/e/logs" / f"{n}.log", s) for n in ("e301on", "ekill", "ekill2", "eg") for s in (30, 60)]
t1 += [(STAGE / "tests/r/logs/r301on.log", 120), (STAGE / "tests2/r/logs/rkill.log", 120)]
for i, (log, step) in enumerate(t1):
    text = log.read_bytes()
    a, _ = run(old, text, step, f"t1_{i}_old")
    b, (kept, dropped, last, nuls, gap) = run(new, text, step, f"t1_{i}_new")
    check(f"T1 {log.parent.parent.parent.name}/{log.name} at {step}", a == b and not gap and not nuls,
          f"{kept} kept, {dropped} dropped, last step line {last}, {len(a)} bytes both" if a == b else "outputs differ")

clean = (STAGE / "tests2/e/logs/e301on.log").read_bytes()
lines = clean.decode().splitlines(keepends=True)
index = {int(new.STEP_LINE.match(l).group(1)): i for i, l in enumerate(lines) if new.STEP_LINE.match(l)}

# T2: the log loses its lines from the step-50 line on (the last kept step line is 26); the save is at 60, then 30
short = "".join(lines[: index[50] - sum(1 for k in index if k == 50) + 1 - 1]).encode()
short = "".join(l for j, l in enumerate(lines) if j < min(i for i, l2 in enumerate(lines) if l2.startswith("step    50"))).encode()
b, (kept, dropped, last, nuls, gap) = run(new, short, 60, "t2_60")
want = short + b"log lines after step 26 were lost when the job stopped; training continues from the save at step 60\n"
check("T2 gap at 60: every line kept and the gap line added", b == want and last == 26 and gap and dropped == 0,
      repr(b.decode().splitlines()[-1]))
b, (kept, dropped, last, nuls, gap) = run(new, short, 30, "t2_30")
a, _ = run(old, short, 30, "t2_30_old")
check("T2 no gap at 30 (step 26 >= 50 x floor(30/50) = 0)", b == a == short and not gap)
b, (_, _, last, _, gap) = run(new, b"a first line\n", 30, "t2_none")
check("T2 (beyond the list) no step line at all", gap and last is None and b.endswith(
    b"the log held no step line when the job stopped; training continues from the save at step 30\n"))

# T3: the first step line past the save (the step-76 line) begins with NUL bytes
n76 = min(i for i, l in enumerate(lines) if l.startswith("step    76"))
nul = "".join(("\x00" * 37 + l) if j == n76 else l for j, l in enumerate(lines)).encode()
want, _ = run(new, clean, 60, "t3_clean")
b, (kept, dropped, last, nuls, gap) = run(new, nul, 60, "t3_new")
a, _ = run(old, nul, 60, "t3_old")
check("T3 cut at the NUL-led step-76 line, no NUL left, equals the clean cut", b == want and b"\x00" not in b and nuls == 37,
      f"old cut keeps {len(step_lines(a.replace(chr(0).encode(), b'')))} step lines with the step-76 line among them, "
      f"new keeps {len(step_lines(b))}")
n1, n26 = (min(i for i, l in enumerate(lines) if l.startswith(f"step {k:5d}")) for k in (1, 26))
inside = "".join(("\x00" * 5 + l) if j == n1 else (l[:20] + "\x00" * 9 + l[20:]) if j == n26 else l
                 for j, l in enumerate(lines)).encode()
b, (_, _, _, nuls, gap) = run(new, inside, 60, "t3_inside")
check("T3 NULs inside kept lines dropped, nothing else changed", b == want and nuls == 14 and not gap)

shutil.rmtree(work)
print("ALL PASS" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
