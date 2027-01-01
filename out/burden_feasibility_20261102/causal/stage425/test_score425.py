"""Stage 425: the scoring program on made-up numbers with known answers. No real data. usage: python test_score425.py FOLDER"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import score425 as S

O = Path(sys.argv[1])
shutil.rmtree(O, ignore_errors=True)
r, L = np.random.default_rng(0), S.LIST
n, q = 420, 12
study = np.sort(r.choice(4, n, p=[.5, .26, .17, .07]))

# 1. people: made-up GIF files in the real layout, among them a person without a file, one with an empty measure, one failed outline, one of another study
hidden = r.normal(size=(n, q))
mixing = r.normal(size=(q, 162)) / np.sqrt(q)
head = .1 * r.normal(size=n)
ml = np.exp(1.5 + .25 * hidden @ mixing + .05 * r.normal(size=(n, 162)) + head[:, None] + .4 * r.normal(size=(4, 162))[study])
at = {x: i for i, x in enumerate(L["labels"])}
ml[:, at["5th Ventricle"]] = 0
ml[7, at["Left Hippocampus"]], ml[9, at["Left Caudate"]] = 0, 1e5
ml[r.random(n) < .1, at["Left Claustrum"]] = 0  # often empty: this measure must go, not its people
ids = np.array([f"{S.STUDIES[s]}/sub-M{i}/ses-1" for i, s in enumerate(study)] + ["ADNI_MRI/sub-Z/ses-1"])
item = "<item><number>1</number><name>{}</name><tissues>1</tissues><volumeProb>{!r}</volumeProb></item>"
for i in range(n):
    f = O / "gif" / S.STUDIES[study[i]] / "derivatives/GIF" / f"sub-M{i}" / "ses-1" / "anat" / f"sub-M{i}_XML.xml"
    if i != 5:
        f.parent.mkdir(parents=True)
        f.write_text("<document><labels>" + "".join(item.format(x, float(v)) for x, v in zip(L["labels"], ml[i])) + "</labels></document>")
(O / "bank").mkdir()
np.save(O / "bank/train_ids.npy", ids), np.save(O / "keep.npy", np.arange(n + 1))
S.people(SimpleNamespace(o=O, gif=O / "gif", bank=O / "bank", keep=O / "keep.npy"))
info = json.loads((O / "people.json").read_text())
assert info["people"] == n - 2 and info["left out"]["no GIF file"] == 1 and info["left out"]["people with an empty measure"] == 1, info
assert info["left out"]["measures empty in more than 1 in 100"] == ["Left Claustrum"] and info["left out"]["values held at five spreads"] >= 1 and sum(info["measures"].values()) == 145
p = S.People(O)
stay = np.setdiff1d(np.arange(n), [5, 7])
j = p.names.index("Right Putamen")
assert np.allclose(p.y[3, j], np.log1p(1000 * ml[3, at["Right Putamen"]]))
third = p.names.index("3rd Ventricle")
assert np.allclose(p.y[0, third], np.log1p(1000 * (ml[0, at["3rd Ventricle"]] + ml[0, at["3rd Ventricle (Posterior part)"]])))
assert np.isclose(p.head[0], np.log(ml[0, [i for x, i in at.items() if x not in L["not part of the head size"]]].sum()))
for k in range(4):
    c = [int((p.study[o] == k).sum()) for _, o in p.folds]
    assert max(c) - min(c) <= 1, c
assert p.head[list(stay).index(9)] < np.percentile(p.head, 75) + 1  # the wild outline is held in the head size too
grey = S.MORE["total grey matter"]
assert np.isclose(p.more[3, 0], np.log1p(1000 * ml[3, [at[x] for x in grey]].sum())) and np.isclose(p.more[3, 1], np.log1p(1000 * (ml[3, at["Left Lesion"]] + ml[3, at["Right Lesion"]])))
assert not {x for v in L["inside the brain"].values() for x in v} & set(S.MORE["white-matter lesions"]) and not any("White" in x or "Vent" in x for x in grey)
print("PASS 1: people, files, empty measures, folds even in every study")

# 2. codes with known contents. Every code also carries its study strongly.
h, m = hidden[stay], len(stay)


def code(keep, noise=.3, seed=0, study_only=False):
    z = np.random.default_rng(seed)
    x = h[:, :keep] @ z.normal(size=(keep, 512)) if keep else np.zeros((m, 512))
    out = [x + noise * np.sqrt(max(keep, 1)) * z.normal(size=(m, 512)) + 20 * z.normal(size=(4, 512))[p.study] for _ in range(2)]
    return np.stack(out).astype(np.float32)


rows = np.random.default_rng(3).permutation(n)  # the export keeps everybody, in another order, also those without volumes
back = {v: i for i, v in enumerate(stay)}
digest = str(np.load(O / "people.npz")["who_file"])


def store(name, x):
    full = np.random.default_rng(5).normal(size=(2, n, 512)).astype(np.float32)
    for i, v in enumerate(rows):
        if v in back:
            full[:, i] = x[:, back[v]]
    S.put(O / f"codes/{name}.npz", code=full, rows=rows, study=study[rows], who_file=digest)


for kind, keep in {"n": q, "c": 8, "a": 5, "r": q}.items():
    for i, s in enumerate(S.SEEDS):
        store(f"{kind}{s}", code(keep, seed=100 * ord(kind) + i))
store("study", code(0, seed=7))

one = S.load(O, "n42")
assert np.array_equal(one, code(q, seed=100 * ord("n")))  # matched by row although the order differs
for change in ({"who_file": "x"}, {"rows": rows[::-1]}, {"rows": np.where(rows == 0, 9999, rows)}):
    with np.load(O / "codes/n42.npz") as d:
        S.put(O / "codes/bad.npz", **({k: d[k] for k in d.files} | change))
    try:
        S.load(O, "bad")
        raise AssertionError(change)
    except SystemExit:
        pass
try:
    next(S.kernels(p, np.stack([one[0], one[0]])))
    raise AssertionError("one scan twice was accepted")
except SystemExit:
    pass
print("PASS 2: codes and volumes are matched by person; other people, another order and one scan read twice are refused")

# 3. the reader on products is the usual reader on the columns
import bias304 as F

x = np.concatenate(list(S.load(O, "c42").astype(float)), axis=1)
fit, out, kern = next(S.kernels(p, S.load(O, "c42")))
where = lambda v, w: v - np.stack([v[fit][p.study[fit] == k].mean(0) for k in range(4)])[w]
z = where(x, p.study)
z = z / z[fit].std(0)
t = S.without(p.base, p.y, fit)
import score260

far = np.abs(score260.kprime_columns(kern, t[fit], score260.GRIDS["wide"]["ridge"])[0] - F.reader(z[fit], z[out], t[fit])["kernel"]).max() / t.std()
assert far < 1e-6, far
print(f"PASS 3: the same predictions as the usual reader ({far:.0e} of a spread)")

# 4. run as the job would
for cmd in ("read", "bias"):
    subprocess.run([sys.executable, S.__file__, cmd, str(O), "--jobs", "4"], check=True, stdout=subprocess.DEVNULL)
S.read(O, "study"), S.bias(O, "study")
g = S.weights(p)["both kinds"]
alone = np.load(O / "parts/study.npz")["all"][0] @ g
raw = p.y - p.y.mean(0)
means = np.stack([raw[p.study == k].mean(0) for k in range(4)])[p.study]
naive = 1 - ((raw - means) ** 2).sum(0) / (raw**2).sum(0)
assert alone <= .01 and naive @ g > .3
b = np.load(O / "bias/study.npz")
assert abs((b["gentler"][0] - b["nothing"][0]) @ g) < .03 and b["nothing"][0] @ g > .3, ((b["gentler"][0] - b["nothing"][0]) @ g, b["nothing"][0] @ g)
# fitted on three studies, judged on the fourth: the same shared content is found although each study has its own large shift
with np.load(O / "parts/n42.npz") as d:
    away, home, extra = [float(d[f"unseen{k}"][0] @ g) for k in range(4)], [float(d[f"study{k}"][0] @ g) for k in range(4)], d["more"][0]
with np.load(O / "parts/study.npz") as d:
    assert max(float(d[f"unseen{k}"][0] @ g) for k in range(4)) < .05
assert min(away[1:]) > .1 and extra.shape == (2,), (away, home)  # the largest study judged: only 230 people fit
print("read inside / fitted elsewhere, by study:", " ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(home, away)), "| grey matter, lesions:", extra.round(2))
print(f"PASS 4: a code that knows only the study reads {alone:.3f} (counted across studies it would be {naive @ g:.2f}) and takes away no bias ({b['gentler'][0] @ g:.3f} of {b['nothing'][0] @ g:.3f})")

# 5. R2 inside the studies, counted by hand for one measure and one draw
rng_y, rng_p = r.normal(size=(m, 2)), r.normal(size=(m, 2))
w = p.weight[3]
top = sum(w[i] * (rng_y[i, 1] - rng_p[i, 1]) ** 2 for i in range(m))
low = sum(w[i] * (rng_y[i, 1] - np.average(rng_y[p.study == p.study[i], 1], weights=w[p.study == p.study[i]])) ** 2 for i in range(m))
assert np.isclose(S.share(p, rng_y, rng_p)[3, 1], top / low)
assert all(p.weight[5][p.study == k].sum() == (p.study == k).sum() for k in range(4))
print("PASS 5: R2 inside the studies counted by hand")

# 6. the answers: a true lead is found; the same codes with the names exchanged fail; equal codes are not called a lead
res = S.result(O)
said = list(res["answers"].values())
assert said[:2] + said[3:] == ["HOLDS"] * 3 and said[2] in ("HOLDS", "CAN'T TELL"), said  # n and r hold the same, with their own noise: with 418 people the interval may reach -.02
assert abs(res["gaps"]["r"][0]) < .02
e = res["each measure"]
assert len(e["names"]) == len(e["read"]["n"]) == len(e["bias"]["usual"]["r"]) == 145 and np.isclose(np.array(e["read"]["n"]) @ g, res["readings"]["n; both kinds"][0], atol=1e-4)
assert res["checks"]["C1, a code of other people reads (at most .01)"] <= .01


def again(names, label):
    T = O.parent / f"{O.name}_{label}"
    shutil.rmtree(T, ignore_errors=True)
    for d in ("parts", "bias"):
        (T / d).mkdir(parents=True)
        shutil.copy(O / "parts/mix.npz", T / "parts/mix.npz")
        for k, v in names.items():
            for s in S.SEEDS:
                shutil.copy(O / f"{d}/{v}{s}.npz", T / f"{d}/{k}{s}.npz")
    for f in ("people.npz", "people.json"):
        shutil.copy(O / f, T / f)
    return S.result(T)["answers"]


assert all(v == "DOES NOT HOLD" for v in again({"n": "a", "c": "c", "a": "n", "r": "n"}, "swapped").values())
same = again({"n": "n", "c": "r", "a": "r", "r": "r"}, "equal")
assert [v.split(",")[0] for v in same.values()] == ["DOES NOT HOLD", "DOES NOT HOLD", "HOLDS", "DOES NOT HOLD"], same
v = [[.05, .03, .07], [.05, -.01, .11], [.01, 0, .02], [.02, .01, .035]]
assert [S.ahead(x, .03, (1, 1, 1)) for x in v] == ["HOLDS", "CAN'T TELL", "DOES NOT HOLD", "CAN'T TELL"] and S.ahead(v[0], .03, (1, -1, 1)) == "CAN'T TELL"
assert [S.as_good(x) for x in ([0, -.01, .01], [-.02, -.03, 0], [-.04, -.05, -.03])] == ["HOLDS", "CAN'T TELL", "DOES NOT HOLD"]
print("PASS 6: the four answers are right for a true lead, a reversed one and equal codes")
said = subprocess.run([sys.executable, str(S.HERE / "recount425.py"), str(O), str(O / "gif"), str(O / "bank")], check=True, capture_output=True, text=True).stdout
print(said)
assert said.strip().endswith("RECOUNT AGREES")
print("PASS 7: the second program agrees")
print("ALL TESTS PASS")
