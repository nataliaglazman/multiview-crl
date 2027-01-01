"""Writes job_s328.sh from job_template.sh: the checksums of this stage's files, of the code files that stage 323's job names, and of the saved results on the cluster.
  python3 make_job.py       (in the folder that holds job_template.sh, job_c.sh = stage 323's job, remote_files.txt, cluster_helpers.txt = checksums taken on the cluster)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
code = [x for x in Path("job_c.sh").read_text().splitlines() if x.startswith("check $D/") and "one323" not in x]
# files that the scripts load and stage 323's job did not name (found by the rehearsal, 23 December), as they are on the cluster
code += [f"check $D/{f} {s}" for s, f in (x.split() for x in Path("cluster_helpers.txt").read_text().splitlines())]
remote = dict(reversed(x.split()) for x in Path("remote_files.txt").read_text().splitlines() if re.fullmatch(r"[0-9a-f]{12}  \S+", x))
pairs = (("R1", "P1", "P1t"), ("R256", "P256", "P256t"), ("R128", "P128", "P128t"), ("R64", "P64", "P64t"))
early = ("R1", "P1", "P1t", "R256", "R128", "R64")
reads = [f"{'stage313' if k in early else 'stage315'}/score/parts/read_{k}_{h}.npz" for p in pairs for i, k in enumerate(p) for h in ("T1", "FLAIR", "both", "average")[: 3 if i else 4]]
parts = [f"stage323c/parts/best_{h}_{c}_0_{i}of6.npz" for c in "RE" for h in ("T1", "FLAIR") for i in range(6)] + [f"stage323/parts/best_both_{c}_0_{i}of6.npz" for c in "RE" for i in range(6)]
tables = ["stage105/anchors.csv", "stage138/freesurfer.csv", "bank_n4_64/manifest.csv"]
lines = lambda files: "\n".join(f"check $A/{f} {remote[f]}" for f in files)
job = Path("job_template.sh").read_text()
for mark, text in (("@MINE@", "\n".join(f"check $D/stage328/{f} {sha(f)}" for f in ("pairs328.py", "codes328.json", "sets328.json"))), ("@CODE@", "\n".join(code)),
                   ("@READS@", lines(reads)), ("@PARTS@", lines(parts)), ("@TABLES@", lines(tables))):
    assert job.count(mark) == 1
    job = job.replace(mark, text)
Path("job_s328.sh").write_text(job)
print(job.count("\ncheck $"), "files checked:", len(code), "scripts,", len(reads), "reads,", len(parts), "parts of stage 323")
