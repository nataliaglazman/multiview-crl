"""Stage 380: writes lists380.json, which measures are single, and which of them each one's list leaves out.   python make_lists380.py"""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
TOTALS = {  # sums of other measures in the table: parts + sum would give a left-out measure away
    "ST147SV": "left cortical grey matter", "ST148SV": "right cortical grey matter", "ST149SV": "cortical grey matter", "ST152SV": "cortical white matter", "ST153SV": "subcortical grey matter",
    "ST154SV": "total grey matter", "ST155SV": "everything above the cerebellum", "ST28SA": "area of the left white matter surface"}
CALLOSUM = ("ST2SV", "ST3SV", "ST4SV", "ST5SV", "ST6SV")
KINDS = {"TA": " thick", "SA": " area", "CV": " vol"}

listed = json.loads(next(p for p in (H.parent / "stage371/measures371.json", H.parent / "s371/measures371.json") if p.exists()).read_text())["measures"]
single = [dict(x) for x in listed if x["name"] not in TOTALS]
for x in single:
    name, what = x["name"], x["what"]
    side = next((s for s in ("Left", "Right") if what.startswith(s)), "")
    word = what[len(side) :]
    if name[-2:] in KINDS:
        assert word.endswith(KINDS[name[-2:]]) and side, x
        word = word[: -len(KINDS[name[-2:]])]
    x["structure"], x["side"], x["region"] = "CorpusCallosum" if name in CALLOSUM else word, side, name[:-2]
for x in single:
    x["out A"] = [y["name"] for y in single if y["region"] == x["region"]]
    x["out B"] = [y["name"] for y in single if y["structure"] == x["structure"]]
    del x["chunk"]
(H / "lists380.json").write_text(json.dumps({
    "what": "the 245 single FreeSurfer measures; 'out A': left out of the measure's list in way A (itself and the same region's other kinds), 'out B': also the same region on the other side", "totals left out": TOTALS,
    "measures": single}, indent=0))
if __name__ == "__main__":
    from collections import Counter

    print(len(single), Counter(x["family"] for x in single))
    print("left out in A", Counter(len(x["out A"]) for x in single), "in B", Counter(len(x["out B"]) for x in single))
    for k in (3, 6, 1, 2, 5):
        print(k, [(x["what"], x["out B"]) for x in single if len(x["out B"]) == k][:3])
    assert all(x["name"] in x["out A"] and set(x["out A"]) <= set(x["out B"]) for x in single)
    by = Counter(x["structure"] for x in single)
    print({k: v for k, v in by.items() if v not in (6, 2)})
    print("same structure on two sides:", sum(v == 6 for v in by.values()), "cortical,", sum(v == 2 for v in by.values()), "inner")
