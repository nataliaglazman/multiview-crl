"""Writes job386.sh: this stage's files as they are here, the earlier stages' files with the checksums of jobs that ran on the cluster (371, 383, 361).   python make_job386.py [FOLDER]"""
import hashlib
import re
import sys
from pathlib import Path

H = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
C = Path(__file__).resolve().parents[1]
known = {}
text = (C / "stage371/job371.sh").read_text()
known |= {p: s for p, s in re.findall(r"^check \$D/(\S+) ([0-9a-f]{12})", text, re.M)}
known |= {"adni/" + p: s for p, s in re.findall(r"^check \$A/(\S+) ([0-9a-f]{12})", text, re.M)}
for job in ("stage361/job_groups.sh", "stage383/job383.sh"):
    for p, s in re.findall(r"(\S+):([0-9a-f]{12})", (C / job).read_text()):
        assert known.get(p, s) == s, (p, "two checksums")
        known[p] = s
use = [p for p in known if re.match(r"(stage(304/quick/both304|281/|260/|251/|187/(adni_anchors|code_to_code|own_parts|shared_measures|adni_confounding|measure_names)|90/panel|361/|322/|320/|263/|232/|226/|225/|179/|156/)|adni/(stage105|stage138|bank_n4_64))", p)]
here = ["RULES.md", "ways386.py", "combine386.py", "recount386.py", "measures371.json", "saved386.json"]
pairs = [f"stage386/{f}:{hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]}" for f in here] + [f"{p}:{known[p]}" for p in sorted(use)]
(H / "job386.sh").write_text((Path(__file__).resolve().parent / "job386.template").read_text().replace("@PAIRS@", " ".join(pairs)))
print(len(pairs), "files checked by the job")
for p in sorted(use):
    f = C / p
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()[:12] != known[p]:
        print("differs on this PC:", p)
    elif not f.exists() and not p.startswith("adni/"):
        print("not on this PC:", p)
