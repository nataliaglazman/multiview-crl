"""Writes the checksums of the scorer's own files and of every module it uses into job_score.sh (between #PINS marks)."""
import hashlib
import re
from pathlib import Path

here = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((here / f).read_bytes()).hexdigest()[:12]
known = [x for x in (here / "pins.txt").read_text().splitlines() if "$SCORE_SHA" not in x and "$SPLIT_SHA" not in x]
known += ["check $D/stage311/score311.py 64412dd4fdd7", "check $D/stage311/split311.py 140fbe7bbb6f", "check $D/stage290/score290.py b42814d389d1",
          "check $D/stage260/seeds260.py 480c0515735c", "check $D/stage222/memorisation.py ae0cecd5ed06"]
own = [f"check $D/stage313/score/{f} {sha(f)}" for f in ("score313.py", "split313.py", "stop313.py")]
text = (here / "job_score.sh").read_text()
block = "#PINS\n" + "\n".join(own + sorted(set(known))) + "\n#END PINS\n"
text = re.sub(r"#PINS\n(.*?#END PINS\n)?", lambda m: block, text, count=1, flags=re.S)
(here / "job_score.sh").write_text(text)
print(len(own), "own files and", len(set(known)), "modules pinned; job_score.sh", sha("job_score.sh"))
