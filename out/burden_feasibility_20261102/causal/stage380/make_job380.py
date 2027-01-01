"""Writes job380.sh: stage 371's checked helper files and settings, stage 380's own steps."""
import hashlib
import re
from pathlib import Path

H = Path(__file__).resolve().parent
src = (H.parent / "stage371/job371.sh").read_text().splitlines()
checks = [x for x in src if re.match(r"check (\$|eval)", x) and not re.search(r"stage371/(recount371|rules371)", x)]
own = [f"check $D/stage380/{f} {hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]}" for f in ("rest380.py", "refit380.py", "lists380.json", "rules_frozen.md")]
path = next(x for x in src if x.startswith("export PYTHONPATH=")).replace("$H:", "$H:$D/stage371:", 1)
flags = next(x for x in src if x.startswith("FLAGS="))
(H / "job380.sh").write_text((H / "job380.template").read_text().replace("@CHECKS@", "\n".join(checks + own)).replace("@PATH@", path).replace("@FLAGS@", flags))
print("job380.sh:", len(checks) + len(own), "files checked")
