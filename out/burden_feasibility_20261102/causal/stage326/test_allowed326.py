"""Stage 326's test of allowed326.sh: every combination of what the pilots can say and of the user's words, against the rules written out again here.

    python causal/stage326/test_allowed326.py SCRATCH        (an empty folder; about half a minute)"""

import itertools
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules326 as R  # noqa: E402

root = Path(sys.argv[1])
S = root / "out/burden_feasibility_20261102/causal/stage326"
for f in ("pilot/20", "pilot/10", "gates/s326a40"):
    (S / f).mkdir(parents=True, exist_ok=True)
STATES = ("missed", "learned", R.CLIMBING)


def put(path, text):
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text)


def read(pair):  # what scorelong326.py writes at the end of a long pilot; None: not read yet; "gate": a gate failed
    if pair is None:
        return None
    ok, word = (False, "not read: a gate fails") if pair == "gate" else R.pilot_end(*pair)
    return f"Stage 326, the pilot below 40%\n  THE TEST MAY START: {'yes' if ok else 'no'}\n  THE PILOT'S RULE: {word}\n    spot s16: 0.00\n"


ends = [None, "gate", *itertools.product(STATES, STATES)]  # (sulcal width, the spot)
early = {None: None, 1: f"  THE PILOT'S RULE: {R.pilot_early(1)}\n", 3: f"  THE PILOT'S RULE: {R.pilot_early(3)}\n"}
words = {None: None, "short": "yes\n", "blank": " \n" * 30, "long": '23 Dec, 23:05, the user: "Yes, start it"\n'}
count = allowed = 0
for e20, first, e10, w in itertools.product(ends, early, ends, words):
    if first == 3 and e10 is not None:
        continue  # the runs are stopped after an early "too strong", so there is no end
    put(S / "pilot/20/read.txt", read(e20))
    put(S / "pilot/10/early.txt", early[first])
    put(S / "pilot/10/read.txt", read(e10))
    put(S / "gates/s326a40/word.txt", words[w])
    spot_missed = isinstance(e20, tuple) and e20[1] == "missed" and (e10 is None or (isinstance(e10, tuple) and e10[1] == "missed"))
    not_lost = first == 3 or (isinstance(e10, tuple) and e10[0] != "missed" and R.UNREAD not in e10)
    want = {"s326a40": spot_missed and (not_lost or w == "long"), "s326a20": e20 == ("missed", "missed"), "s326a10": e10 == ("missed", "missed")}
    for tag, yes in want.items():
        got = subprocess.run(["bash", HERE / "allowed326.sh", tag], capture_output=True, text=True, env={**os.environ, "ROOT": str(root)})
        assert (got.returncode == 0) == yes and got.stdout.startswith("yes" if yes else "no") and not got.stderr, (e20, first, e10, w, tag, got)
        count, allowed = count + 1, allowed + yes
print(f"{count} cases, none wrong; allowed in {allowed}")
