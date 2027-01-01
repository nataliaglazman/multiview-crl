"""Writes into job_test338.sh the checksums of this stage's two files, of every module stages 313 and 315 named, and of the 36 code files
(stage 328's list). Usage: python pin336.py"""
import hashlib
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()[:12]
old = re.search(r"#PINS\n(.*?)#END PINS\n", (here.parent / "stage315/score/job_score.sh").read_text(), flags=re.S).group(1).splitlines()
pins = [f"check $D/stage338/{n} {sha(here / n)}" for n in ("test338.py", "score338.py", "pairs.py", "export338.sh", "untrained338.py")] + [f"check $D/stage336/swap336.py {sha(here.parent / 'stage336/swap336.py')}"] + ["check $D/stage276/warm.py 7722db0a2a5e", "check $D/stage276/export276.py 1e1537ea7743", "check $D/stage90/adni_width.py 04369a9e05ec"] + old
codes = json.loads((here.parent / "stage328/codes328.json").read_text())
want = ["R1", "P1t", "P1"]
files = [f"check $A/{codes[k][s]['file']} {codes[k][s]['sha']}" for k in want for s in ("42", "1", "2")]
text = (here / "job_test338.sh").read_text()
for name, lines in (("PINS", pins), ("CODES", files)):
    text = re.sub(rf"#{name}\n(.*?)#END {name}\n", lambda m: "\n".join([f"#{name}", *lines, f"#END {name}"]) + "\n", text, count=1, flags=re.S)
(here / "job_test338.sh").write_text(text)
print(len(pins), "modules and", len(files), "code files pinned")
