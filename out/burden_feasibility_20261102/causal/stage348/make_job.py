"""Writes job_s348.sh from its three pieces; the checks are stage 344's for the helper files plus this stage's."""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256((H / f).read_bytes()).hexdigest()[:12]
mine = [f"check $D/stage348/{f} {sha(f)}" for f in ("stable348.py", "recount348.py")]
other = ["check $D/stage222/seed_stability.py daf32adad324", "check $D/stage338/untrained338.py 24780f61f2c6", "check $D/stage276/warm.py 7722db0a2a5e", "check $D/stage276/export276.py 1e1537ea7743", "check $D/stage90/adni_width.py 04369a9e05ec"]
(H / "job_s348.sh").write_text((H / "head.part").read_text() + "\n".join([(H / "checks.part").read_text().strip(), *other, *mine]) + "\n" + (H / "tail.part").read_text())
print("job_s348.sh", sha("job_s348.sh"))
