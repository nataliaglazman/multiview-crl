"""Writes the checksums of this stage's and older stages' programs into the job scripts, in place.   python sums432.py"""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("job_train432.sh").read()
t = re.sub(r"(stage\d+/[\w.]+):[0-9a-f]{12}", lambda m: m[0] if "adni_width" in m[1] else f"{m[1]}:{sha('../' + m[1])}", t)
open("job_train432.sh", "w").write(t)
s = open("job_score432.sh").read()
s = re.sub(r"check \$H/([\w.]+) [0-9a-f]{12}", lambda m: f"check $H/{m[1]} {sha(m[1])}", s)
open("job_score432.sh", "w").write(s)
