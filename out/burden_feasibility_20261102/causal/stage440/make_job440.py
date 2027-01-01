import hashlib
import re
from pathlib import Path

import mem440

H = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
line = re.search(r"for pair in (.*?); do", (H.parent / "stage391/job391.sh").read_text()).group(1).split()
old = [p for p in line if not p.startswith("stage391/")]
own = [f"stage440/{f}:{sha(H / f)}" for f in ("RULES.md", "RULES_ADD.md", "mem440.py")]
codes = [f"adni/{f}:{h}" for f, h in mem440.FILES.values()]
assert len(codes) == 21 and len(old) == 20
(H / "job440.sh").write_text((H / "job440.template").read_text().replace("@PAIRS@", " ".join(own + old + codes)))
print(len(own + old + codes), "files checked,", len(codes), "of them codes")
