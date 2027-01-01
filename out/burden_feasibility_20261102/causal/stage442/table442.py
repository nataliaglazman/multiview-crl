"""Stage 442: the table of scanner groups, in the order of the 2 mm bank's rows. T1 scanner models with at least 64 training people stand alone; the rest are joined by maker; a person without a full header goes to other Siemens.
Holds one number a person and no IDs; stays on this PC and the cluster. Prints group sizes only.   python table442.py OUT.npz"""
import csv
import hashlib
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage439"))
import scanners439 as S  # noqa: E402

ALONE = {"prisma fit": "Prisma Fit", "skyra": "Skyra", "prisma": "Prisma", "discovery mr750": "MR750", "triotim": "Trio", "ingenia": "Ingenia"}
NAMES = [*ALONE.values(), "other Siemens", "other GE", "other Philips"]


def group(found):
    maker, model = found[0].get("t1", ("", ""))[:2]
    model = re.sub(r"^magnetom ", "", model)
    name = ALONE.get(model) or {"GE": "other GE", "Philips": "other Philips"}.get(maker if model else "", "other Siemens")
    return NAMES.index(name)


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(S.L / "manifest.csv")) if r["excluded"] == "0"]
    out = {}
    for split in ("train", "val"):
        mine = sorted((r for r in rows if r["split"] == split), key=lambda r: int(r["row"]))
        assert [int(r["row"]) for r in mine] == list(range(len(mine)))
        ids = [r["subject"] for r in mine]
        with ProcessPoolExecutor(2) as p:
            out[split] = np.array([group(f) for f in p.map(S.person, ids, chunksize=16)])
        out["ids_sha_" + split] = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        n = Counter(out[split].tolist())
        print(split, len(ids), {name: n[k] for k, name in enumerate(NAMES)})
    np.savez(sys.argv[1], names=np.array(NAMES), **out)
