"""Post hoc breadth check against the strongest local autoencoders at both resolutions."""
import numpy as np
import pandas as pd

from anatomy import ROOT, describe, save

folder = ROOT.parent / "stage460/back"
table = pd.read_csv(folder / "measures.csv")
assert len(table) == 146 and table["GIF volume"].is_unique
codes = dict(zip("ncabosepqtu", table.columns[2:]))
assert codes["o"].endswith("(420)") and codes["b"].endswith("(427)")
rows = []
with np.load(folder / "draws.npz") as draws:
    for k in ("s", "e", "b"):
        gains = table[codes["o"]] - table[codes[k]]
        check = gains.groupby(table.kind).mean().mean()
        score = describe(draws["o"] - draws[k], False)
        np.testing.assert_allclose(check, score[0], atol=.0002)
        rows.append(dict(comparator=codes[k], count=len(gains), wins=sum(gains>0),
                         ties=sum(gains==0), median=gains.median(),
                         **dict(zip(("gap","lo","hi","s42","s1","s2"), score))))
save("breadth.csv", rows)
