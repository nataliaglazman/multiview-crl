"""Claim stage 315: an item at the top of STAGES_CLAIMED.md, a row at the top of HANDOFF.md section 8's table and the
next free number, in one go. Refuses if 315 is taken or a file changes meanwhile. claim313.py, adapted."""
import os
import re
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
h, c = root / "HANDOFF.md", root / "STAGES_CLAIMED.md"
ht, ct = h.read_text(), c.read_text()
assert ht.count("(the next free number is 315)") == 1, "315 is no longer free"
assert not re.search(r"^- 315 is ", ct, re.M) and not re.search(r"^\| 315 \|", ht, re.M), "315 is claimed"
now = time.strftime("%H:%M", time.gmtime())
item = (
    "- 315 is desktop session 0cb0e764's matching 1 mm autoencoders at narrower codes (the session of stages 311 and 313): stage 313's P1 job "
    "at 256, 128 and 64 units, the partners of its R256, R128 and R64, so that at every width only the loss differs. Seeds 42, 1 and 2, so nine GPU "
    f"runs, then one CPU scoring job. Claimed 22 Dec 2026 at {now} GMT. The user: \"let's also train the matching autoencoders at 256, 128 and 64 if "
    "they don't exist\". Writes causal/stage315/ and, on Run:ai, stage315/, adni/stage315/ and nine new folders in adni/runs/; reads stage 313's "
    "runs, exports, trainer copy and scorer, and the stages those read, without changing them.\n")
first = re.search(r"^- 314 is ", ct, re.M)
assert first, "no 314 item"
ct2 = ct[:first.start()] + item + ct[first.start():]
row = ("| 315 | at 1 mm, with only the loss changed, does the contrastive model's lead grow as the code narrows? P1's job at 256, 128 and 64 units, against stage "
       f"313's R256, R128 and R64 | claimed 22 Dec {now} (desktop session 0cb0e764; the user: \"let's also train the matching autoencoders at 256, 128 "
       "and 64 if they don't exist\"); nine GPU runs | pending |\n")
at = re.search(r"^\| 314 \|", ht, re.M)
assert at, "no 314 row"
ht2 = (ht[:at.start()] + row + ht[at.start():]).replace("(the next free number is 315)", "(the next free number is 316)")
assert len(ht2.encode()) < 80000, len(ht2.encode())
assert h.read_text() == ht and c.read_text() == ct, "changed meanwhile"
for path, text in ((h, ht2), (c, ct2)):
    tmp = path.with_name(path.name + ".part315")
    tmp.write_text(text)
    os.chmod(tmp, path.stat().st_mode)
    os.replace(tmp, path)
print("claimed 315 at", now, "| HANDOFF.md", len(ht2.encode()), "bytes")
