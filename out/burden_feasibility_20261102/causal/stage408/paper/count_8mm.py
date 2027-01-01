"""After stage 408, exploratory: stage 395's count (its own function) for the 8 mm layers; and two differences from the saved draws. No new run."""
import contextlib, io, json, sys, types
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parent; C = P.parents[1]
new = json.loads((P / "rows406.json").read_text()) | json.loads((P / "rows408.json").read_text())
assert all(set(r) == {"price", "bias", "unread"} and all(len(v) == 253 for v in r.values()) for r in new.values())
S = (42, 1, 2, 3, 4, 5)
sets = {"Rc": [f"Rc{i}" for i in range(3)], "SimCLR uncut": ["Sf"], "regions contrastive 8 mm": [f"p8c{i}" for i in range(3)], "whole brain contrastive 8 mm": [f"p8_c{s}" for s in S], "regions autoencoder 8 mm": ["p8a"],
        "whole brain autoencoder 8 mm": [f"p8_a{s}" for s in S], "regions untrained 8 mm": [f"p8u{i}" for i in range(3)], "whole brain untrained 8 mm": [f"start{s}" for s in S], "whole-brain contrastive codes": [f"code_c{s}" for s in S], "same, seeds 42 1 2": [f"code_c{s}" for s in S[:3]]}
rows = {f"{a}_{i}_side": new[f"{b}_0_side"] for a, bs in sets.items() for i, b in enumerate(bs)}
(P / "rows_8mm.json").write_text(json.dumps(rows))
sys.argv = ["count395.py", "count", str(P / "rows_8mm.json"), str(P / "count_8mm.json")]
src = C / "stage395/count395.py"; m = types.ModuleType("count395"); m.__file__ = str(src); buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(src.read_text(), str(src), "exec"), m.__dict__)
print(buf.getvalue().splitlines()[0][:14], buf.getvalue().splitlines()[0][-150:])
for a, v in json.loads((P / "count_8mm.json").read_text()).items():
    _, mid, p = m.numbers(rows, a); s = (mid / p)[m.KEEP]
    print(f"{a}: {v['halved']} runs {v['each_run']} kinds {[x[0] for x in v['by_kind'].values()]} | .48-.50 {int(((s > .48) & (s <= .5)).sum())}, .50-.52 {int(((s > .5) & (s <= .52)).sum())}")
Q = np.random.default_rng
d8, d6 = np.load(C / "stage408/back/bias_draws.npz"), np.load(C / "stage406/back/bias_draws.npz"); r6, r4 = np.load(C / "stage406/back/draws.npz"), np.load(C / "stage400/back/draws.npz")
names = list(json.loads((C / "stage400/back/result.json").read_text())["arms"]); arm = lambda k: r4["arm%02d" % names.index(k)]
def at(d, x): return x[:, :, [str(g) for g in d["groups"]].index("253, families alike")]
def draw(x, tag):
    pick = Q([408, tag, len(x)]).integers(0, len(x), (1000, len(x))); return np.r_[x[:, 0].mean(), x[pick, np.arange(1, 1001)[:, None]].mean(1)]
def show(t, x, y, paired):
    v = draw(x, 1) - draw(y, 1 if paired else 2); print(t, "%+.4f [%+.4f, %+.4f]" % (v[0], *np.percentile(v[1:], [2.5, 97.5])), (x[:, 0] - y[:, 0]).round(4) if paired else "")
for key in ("bias", "usual"):
    show(f"{key}: whole brain, trained codes minus own starts at 8 mm", at(d6, d6[f"code_c_{key}"]), at(d8, d8[f"whole brain untrained 8 mm; {key}"]), True)
    show(f"{key}: regions, trained codes minus untrained at 8 mm", at(d8, d8[f"regions codes; {key}"]), at(d8, d8[f"regions untrained 8 mm; {key}"]), False)
show("R2: whole brain, trained codes minus own starts at 8 mm", at(r6, r6["code_c"]), at(r6, r6["p8_u"]), True)
show("R2: regions, trained codes minus untrained at 8 mm", at(r4, arm("codes, contrastive")), at(r4, arm("8 mm, untrained")), False)
