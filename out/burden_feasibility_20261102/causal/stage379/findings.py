"""Print additional descriptions without changing the decision rule."""
import json
from collections import Counter

import numpy as np

from report import S, freeze_check


def describe():
    z = freeze_check()
    import csv
    with (S.parent/"stage378/by_model.csv").open() as f:
        labels={r["name"]:r for r in csv.DictReader(f)}
    for title, keep in [("all",lambda r:r["bank"]=="main"),("faint",lambda r:r["bank"]=="faint"),
                        ("strong",lambda r:r["bank"]=="strong"),("five",lambda r:r["group"]=="tau1")]:
        sub = [z[n] for n in z if keep(labels[n])]
        for kind in ("whole","local"):
            rows = [v[kind+"_best"] for v in sub]
            print(title,kind,Counter(r["scale"] for r in rows),"common locations",Counter((r["scale"],r.get("cube")) for r in rows).most_common(3))
            print("baseline augmented gain shuffled by_direction first second, median and range in pp")
            t=np.array([[r[k] for k in ("base","aug","gain","shuffled","t1_to_flair","flair_to_t1","first","second")] for r in rows])
            print(np.round(100*np.array([np.median(t,0),t.min(0),t.max(0)]),3))
    print("cases retaining strong evidence of gain when shuffled")
    for kind in ("whole","local"):
        print(kind,sum(v[kind+"_best"]["shuffled"]>.03 for v in z.values()))
    print(json.loads((S/"manifest.json").read_text())["scores"])


if __name__=="__main__":
    describe()
