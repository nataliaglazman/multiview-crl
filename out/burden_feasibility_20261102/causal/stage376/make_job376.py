"""Writes job376.sh: stage 371's checked helper files and settings, stage 376's own steps."""
import hashlib
import re

src = open("../stage371/job371.sh").read().splitlines()
checks = [x for x in src if re.match(r"check (\$|eval)", x) and not re.search(r"stage371/(recount371|rules371)", x)]
own = [f"check $D/stage376/{f} {hashlib.sha256(open(f, 'rb').read()).hexdigest()[:12]}" for f in ("score376.py", "refit376.py", "codes376.json", "rules_frozen.md", "amendment_frozen.md", "groups376.json")]
path = next(x for x in src if x.startswith("export PYTHONPATH=")).replace("$H:", "$H:$D/stage371:", 1)
flags = next(x for x in src if x.startswith("FLAGS="))
job = open("job376.template").read()
open("job376.sh", "w").write(job.replace("@CHECKS@", "\n".join(checks + own)).replace("@PATH@", path).replace("@FLAGS@", flags))
