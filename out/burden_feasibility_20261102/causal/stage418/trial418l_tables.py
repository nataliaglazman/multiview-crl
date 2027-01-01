"""Made-up scanner labels and tables for trial418l.sh.   python trial418l_tables.py ADNI_FOLDER_OF_THE_REHEARSAL"""
import csv
import sys
from pathlib import Path

import numpy as np

A = Path(sys.argv[1])
assert "stage418_trial" in str(A.resolve())
ids, rng = np.load(A / "stage384/ids.npy").astype(str), np.random.default_rng(3)
kinds = [("MPRAGE", "FLAIR_a"), ("IRSPGR", "FLAIR_b"), ("MPRAGE_SENSE", "FLAIR_c")]
rows = [(s, *(f"000_S_1_{q}_{i}_RAS.nii.gz" for q in kinds[rng.integers(3)]), i) for i, s in enumerate(ids)]


def table(path, head, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)   # never through a link into another rehearsal
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([head.split(","), *body])


table(A / "stage105/anchors.csv", "subject,t1_file,t1_date,flair_file,flair_image_id,flair_date,pair_gap_days,field_strength,phase,icv", [(s, t, "2015-05-01", f, f"I{i}", "2015-05-01", 0, rng.choice(["1.5", "3"]), rng.choice(["ADNI2", "ADNI3"]), 1500 + rng.normal() * 100) for s, t, f, i in rows])
table(A / "bank_n4_64/manifest.csv", "subject,group,excluded,t1_file,flair_file,mask_ml_t1", [(s, "CN", 0, t, f, 1300 + rng.normal() * 90) for s, t, f, i in rows])
T = A / "stage173/tables"
table(T / "UCD_WMH_07Dec2026.csv", "PTID,IMAGEUID,EXAMDATE,STATUS,TOTAL_WMH", [(s, i, "2015-05-01", "", np.exp(rng.normal())) for s, t, f, i in rows if i % 5])
for n in ("DTIROI_MEAN_10Dec2026", "UCBERKELEY_AMY_6MM_10Dec2026", "VITALS_10Dec2026", "MODHACH_10Dec2026", "MEDHIST_10Dec2026"):
    table(T / f"{n}.csv", "PTID,EXAMDATE,SCANDATE,VISDATE,USERDATE", [])
