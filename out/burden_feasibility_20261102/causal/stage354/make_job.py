"""Writes job_s354.sh: stage 348's checks and head, this stage's files and steps."""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
B = H.parent / "stage348"
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()[:12]
head = (B / "head.part").read_text().replace("Stage 348 (rules: causal/stage348/NOTES.md): do two training runs of the same model learn the same code?", "Stage 354 (rules: causal/stage354/NOTES.md): how much of the run-to-run agreement comes from what only one scan type shows?").replace("348", "354").replace("STABILITY FAILED", "SPLIT FAILED")
checks = (B / "checks.part").read_text().strip().split("\n")
checks += ["check $D/stage222/seed_stability.py daf32adad324", f"check $D/stage348/stable348.py {sha(B / 'stable348.py')}", f"check $D/stage187/nuisance.py {sha(H.parent / 'stage187/nuisance.py')}",
           f"check $D/adni/stage348/result.json {sha(B / 'out/result.json')}", *(f"check $D/stage354/{f} {sha(H / f)}" for f in ("split354.py", "recount354.py"))]
(H / "job_s354.sh").write_text(head + "\n".join(checks) + "\n" + (H / "tail.part").read_text())
print("job_s354.sh", sha(H / "job_s354.sh"))
