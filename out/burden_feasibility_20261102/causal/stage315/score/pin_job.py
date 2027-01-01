"""Writes the checksums of this stage's scorer, stage 313's three scoring files and every module they use into job_score.sh
(between the #PINS marks). The modules' checksums are those that stage 313's job names. Usage: pin_job.py STAGE313_SCORE_DIR"""
import hashlib
import re
import sys
from pathlib import Path

here, before = Path(__file__).resolve().parent, Path(sys.argv[1])
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()[:12]
old = re.search(r"#PINS\n(.*?)#END PINS\n", (before / "job_score.sh").read_text(), flags=re.S).group(1).splitlines()
for line in old:  # stage 313's own files must be the ones its job names
    if "/stage313/score/" in line:
        _, f, h = line.split()
        assert sha(before / f.rsplit("/", 1)[1]) == h, line
text = (here / "job_score.sh").read_text()
block = "#PINS\n" + "\n".join([f"check $D/stage315/score/score315.py {sha(here / 'score315.py')}", *old]) + "\n#END PINS\n"
text = re.sub(r"#PINS\n(.*?#END PINS\n)", lambda m: block, text, count=1, flags=re.S)
(here / "job_score.sh").write_text(text)
print(1 + len(old), "files pinned; job_score.sh", sha(here / "job_score.sh"))
