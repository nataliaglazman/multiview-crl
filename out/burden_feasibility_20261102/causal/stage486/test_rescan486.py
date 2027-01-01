"""Stage 486, part 2: the parts that are new, on made-up numbers.   python test_rescan486.py"""
import numpy as np
import torch

import rescan486 as R

rng, ok = np.random.default_rng(4860), []


def right(name, good):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, flush=True)


units, k = 40, 12
layer = torch.nn.Linear(units, k).double()
train, x = 3 * rng.normal(size=(90, units)) + 1, 2 * rng.normal(size=(25, units))
q = torch.as_tensor(train)
with torch.no_grad():
    want = layer((torch.as_tensor(x) - q.mean(0)) / (q.std(0) + 1e-6)).numpy()
turn = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
got = R.answers(x, train, {n: getattr(layer, n).detach().numpy() for n in ("weight", "bias")})
right("answers: the training's scaling over the training people, its layer, the study's turn", np.abs(got - want @ turn).max() < 1e-12)

# made-up volunteers in the design of the public scans; network b = network a with another visit and another scanner moving it more
f = lambda n: {c: {s: abs(rng.normal(1, .05, n)) for s in ("standard", "raw", "cohort")} for c in R.CONDITIONS}
fill = lambda far, up: {"far": {c: {s: x * up for s, x in q.items()} for c, q in far.items()}, "told": {"scanner": {v: np.full(20, .5) for v in R.A.VIEWS}}, "contrast": {v: {"shift": np.full(30, up), "told": .1} for v in R.A.VIEWS},
                        "spread": {v: {"halves": np.arange(100) * up} for v in R.A.VIEWS}, "extra": {"excess_same_nine": np.full((3, 9), up)}}
far = f(20)
up, down, same = R.beside(fill(far, 1), fill(far, 1.2)), R.beside(fill(far, 1), fill(far, .8)), R.beside(fill(far, 1), fill(far, 1))
right("moves more: HIGHER; less: LOWER; the same: UNRESOLVED", [{q[c]["word"] for c in R.CONDITIONS} for q in (up, down, same)] == [{"HIGHER"}, {"LOWER"}, {"UNRESOLVED"}])
mixed = fill(far, 1.2)
mixed["far"]["repeat"]["raw"] = far["repeat"]["raw"] * .9
right("one other scaling disagrees: UNRESOLVED", R.beside(fill(far, 1), mixed)["repeat"]["word"] == "UNRESOLVED")
right("a difference is the second minus the first", abs(up["contrast"]["t1"][0] - .2) < 1e-9 and up["wider in halves, of 100"]["t1"] == 99)
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
