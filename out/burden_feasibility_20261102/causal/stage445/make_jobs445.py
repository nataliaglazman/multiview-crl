"""Writes the checksums into job_train445.sh and makes job_score445.sh.   python make_jobs445.py   (in causal/stage445)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
OWN = {f: sha(f) for f in ("RULES.md", "RULES_ADD.md", "encode445.py", "score445.py", "second445.py", "check445.py")}
OLD = Path("../stage364/job_train364.sh").read_text() + Path("../stage364/job_score364.sh").read_text()
found = dict(re.findall(r"(stage\d+/\w+\.\w+):(\w{12})", OLD))
DRAW = ("stage355/pilot355.py stage355/next355.py stage355/spots355.py stage343/spots343.py stage340/spot340.py stage340/again340.py stage330/window330.py stage345/score345.py stage305/score305.py stage281/core281.py stage260/score260.py stage187/code_to_code.py").split()
RUN = "stage364/banks.sha256 stage333/whole333.py stage305/region305.py stage301/warm.py stage301/run_resumable.sh stage301/resume301.py stage228/warm.py stage228/export228.py stage90/adni_width.py".split()
t = Path("job_train445.sh").read_text()
pairs = " ".join([f"stage445/{f}:{OWN[f]}" for f in ("RULES.md", "RULES_ADD.md", "encode445.py", "check445.py")] + [f"{f}:{found[f]}" for f in RUN + DRAW])
t, n = re.subn(r"for pair in [^;]+; do", lambda _: f"for pair in {pairs}; do", t)
assert n == 1
Path("job_train445.sh").write_text(t)

j = Path("../stage371/job371.sh").read_text()
lines = [x for x in j.splitlines() if re.match(r"check \S+ \w{12}$", x) and "recount371" not in x and "rules371" not in x]
lines = sorted(set(lines) | {f"check $D/{f} {found[f]}" for f in RUN + DRAW} | {f"check $D/stage445/{f} {s}" for f, s in OWN.items()} | {"check $A/stage355/place.json 8ebd35b20030", "check $A/stage355/draw/draw_flair.npz d33683eb00f6", "check $A/stage355/draw/draw_t1.npz e0ca8bca21d3"})
flags = re.search(r'^FLAGS="(.*)"$', j, re.M)[1]
body = Path("job_score445.in").read_text().replace("@CHECKS@", "\n".join(lines)).replace("@FLAGS@", flags)
Path("job_score445.sh").write_text(body)
print(len(lines), "files are checked by checksum")
