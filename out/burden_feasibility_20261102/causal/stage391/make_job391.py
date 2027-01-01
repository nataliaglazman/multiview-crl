import hashlib, re
from pathlib import Path
H = Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
old = re.search(r"for pair in (.*?); do", (H.parent / "stage386/job386.sh").read_text()).group(1).split()
old = [p for p in old if re.match(r"(adni/|stage386/(ways|combine|measures)|stage(304|281|260|251|187|90)/)", p)]
pairs = [f"stage391/{f}:{sha(H / f)}" for f in ("RULES.md", "mem391.py")] + old + ["stage222/memorisation.py:ae0cecd5ed06", "stage222/seed_stability.py:daf32adad324"]
(H / "job391.sh").write_text((H / "job391.template").read_text().replace("@PAIRS@", " ".join(pairs)))
print(len(pairs), "files checked")
