"""Stage 434, first step: how many people have which markers (counts and days only, no link looked at).   python count434.py OUT.json ADNI --anchors CSV --manifest CSV --freesurfer CSV"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import graph322 as B
import graph325 as M

q = argparse.ArgumentParser()
for x in ("out", "adni", "--anchors", "--manifest", "--freesurfer"):
    q.add_argument(x)
a = q.parse_args()
names = [*B.MARKERS]
c = {d: M.cohort(a, d) for d in (365, 730)}
plain = B.nearest
B.nearest = lambda *k: plain(*k)[::-1]
days = M.cohort.__globals__["B"].tables
import biomarker_graph as BG  # noqa: E402

ids = np.concatenate([np.load(Path(a.adni) / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in B.G.SPLITS])[c[730].rows]
main, B.NEAR = BG.main_subjects(a.anchors, a.manifest), 730
far = np.abs(days(Path(a.adni), [(s, main[s][0]) for s in ids])[3].astype(float))
B.nearest = plain
with np.load(Path(a.adni) / "stage384/local/people.npz") as d:
    fs = np.isin(c[730].rows, d["rows"])
sets = {"all six": names, "no amyloid PET": names[1:], "no PET": ["ab42_40", "ptau217", "nfl", "gfap"], "no PET, no GFAP": ["ab42_40", "ptau217", "nfl"], "p-tau217, Abeta42/40": ["ab42_40", "ptau217"],
        "both PET": ["amyloid", "tau"], "p-tau217, Abeta42/40, amyloid PET": ["ab42_40", "ptau217", "amyloid"], "p-tau217, Abeta42/40, tau PET": ["ab42_40", "ptau217", "tau"], "p-tau217, Abeta42/40, NfL, tau PET": ["ab42_40", "ptau217", "nfl", "tau"], **{n: [n] for n in names}}
out = {"people with both scans, age, sex, APOE4": {"all": len(ids), "unseen": int((~c[730].trained).sum())}, "sets": {}, "days from the scan (median, 90%), unseen, within two years": {}}
for name, use in sets.items():
    at, out["sets"][name] = [names.index(n) for n in use], {}
    for d, cog in itertools.product((365, 730), (False, True)):
        has = np.isfinite(c[d].markers[:, at]).all(1) & (c[d].tested if cog else True)
        new = has & ~c[d].trained
        out["sets"][name][f"{d} days{', cognition' if cog else ''}"] = {"all": int(has.sum()), "unseen": int(new.sum()), "unseen with FreeSurfer": int((new & fs).sum()), "all with FreeSurfer": int((has & fs).sum())}
for j, n in enumerate(names):
    v = far[~c[730].trained, j]
    out["days from the scan (median, 90%), unseen, within two years"][n] = np.nanquantile(v, [.5, .9]).round().tolist()
Path(a.out).write_text(json.dumps(out, indent=1))
print("COUNTED", json.dumps(out))
