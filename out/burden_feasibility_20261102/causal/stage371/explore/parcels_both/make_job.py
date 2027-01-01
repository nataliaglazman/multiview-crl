"""Writes job_averaged.sh from job_averaged.sh.in: the checksums of stage 313's own job, of the codes (all371.FILES), of stage 313's saved parts (taken on the cluster 27 Dec 2026) and of this job's two scripts."""
import hashlib, re
from pathlib import Path
H = Path(__file__).resolve().parent; C = H.parents[2]
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
pins = re.findall(r"^check \$D/\S+ [0-9a-f]{12}$", (C / "stage313/score/job_score.sh").read_text(), re.M)
b = (C / "stage371/job371b.sh").read_text()
pins += [l for l in b.splitlines() if re.match(r"check \$A/(bank_n4_64/manifest|stage105/anchors|stage138/freesurfer)", l)]
t = (C / "stage371/all371.py").read_text()
f16 = re.search(r'"F16": .*?\(\((42, .*?)\)\)\]', t)[1]; r1 = re.search(r'"R1": .*?\(\((42, .*?)\)\)\]', t)[1]
pins += [f"check $A/stage330/joined/F16_s{s}.npz {h}" for s, h in re.findall(r'(\d+), "([0-9a-f]{12})"', f16)]
pins += [f"check $A/stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step{k}.npz {h}" for s, k, h in re.findall(r'(\d+), "(\w+)", "([0-9a-f]{12})"', r1)]
pins += [f"check $A/stage313/score/parts/read_{k}.npz {h}" for k, h in (("R1_average", "cf39f1ad41b6"), ("R1_both", "90ff7b64fd89"), ("P1t_both", "6c36261c081a"))]
pins += [f"check $H/{n} {sha(H / n)}" for n in ("averaged371.py", "parcel_rows.py")]
assert len(pins) == 41 + 3 + 6 + 3 + 2, len(pins)
(H / "job_averaged.sh").write_text((H / "job_averaged.sh.in").read_text().replace("#PINS", "\n".join(pins)))
