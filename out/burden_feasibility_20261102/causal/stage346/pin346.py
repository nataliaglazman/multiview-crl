"""Writes into job_s346.sh the checksums of this stage's files, of stage 338's and 336's modules, of the shared modules job_test338.sh names, and
of the code files, stopping steps and earlier scores (codes346.txt: sha256sum on the cluster, 26 Dec 2026). Usage: python pin346.py"""
import hashlib
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()[:12]
exports_only = ("export338.sh", "untrained338.py", "stage276/", "stage90/adni_width.py")
old = re.search(r"#PINS\n(.*?)#END PINS\n", (here.parent / "stage338/job_test338.sh").read_text(), flags=re.S).group(1).splitlines()
pins = [f"check $D/stage346/{n} {sha(here / n)}" for n in ("few.py", "score346.py")] + [x for x in old if not any(e in x for e in exports_only)]
codes = json.loads((here.parent / "stage328/codes328.json").read_text())
files = [f"check $A/{codes[k][s]['file']} {codes[k][s]['sha']}" for k in ("R1", "P1t") for s in ("42", "1", "2")]
files += [f"check $A/{f} {h[:12]}" for h, f in (x.split() for x in (here / "codes346.txt").read_text().splitlines())]
text = (here / "job_s346.sh").read_text()
for name, lines in (("PINS", pins), ("CODES", files)):
    text = re.sub(rf"#{name}\n(.*?)#END {name}\n", lambda m: "\n".join([f"#{name}", *lines, f"#END {name}"]) + "\n", text, count=1, flags=re.S)
(here / "job_s346.sh").write_text(text)
print(len(pins), "modules and", len(files), "files pinned")
