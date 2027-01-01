"""Stage 450's rehearsal of the reading job on made-up people (stage 384's 430; 250 trained on, 80 new with measures). The made-up answer is built in.   python world450r.py ADNI helps|style|same
T holds signals Z and, in its training people, a personal part both scans share (it memorises). AE holds fewer signals and memorises nobody.
helps: H holds Z and E, memorises nobody, and carries as little of a changed brightness as T. style: H holds Z and E, large parts that only its own scan shows, and more of the brightness. same: H is another T."""
import json
import sys
from pathlib import Path

import numpy as np
import world384r as Z

adni, world = Path(sys.argv[1]), sys.argv[2]
import read450 as R  # noqa: E402
import all371 as X  # noqa: E402
import score305 as S  # noqa: E402

r = np.random.default_rng([450, len(world)])
o = adni / "stage450"
for d in ("style", "logs", "curves"):
    (o / d).mkdir(parents=True, exist_ok=True)
mix = lambda s, noise=1.2: s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** .5 + noise * r.standard_normal((Z.N, 512))
truth = {"moved": r.uniform(-1, 1, (2, Z.N, 6)), "curve": r.uniform(-.3, .3, (2, Z.N))}
trained = np.arange(Z.N) < Z.N_TRAIN


def code(kind):
    w, pers = r.standard_normal((40, 512)) / 40 ** .5, r.standard_normal((Z.N, 40))
    own = kind == "H" and world == "style"
    holds = [Z.Z[:, :14]] if kind == "AE" else [Z.Z[:, :20]] if kind == "S" else [Z.Z] if kind == "T" or world == "same" else [Z.Z, 1.2 * Z.E]
    x = []
    for _ in range(2):
        c = mix(np.hstack(holds)) if not own else mix(np.hstack([*holds])) + 1.5 * r.standard_normal((Z.N, 60)) @ r.standard_normal((60, 512)) / 60 ** .5
        if kind == "T" or (kind == "H" and world == "same"):
            c = c + 1.5 * np.where(trained[:, None], pers, r.standard_normal((Z.N, 40))) @ w
        x.append(c)
    return np.array(x, np.float32)


for k, (path, step) in R.FILES.items():
    for i, s in enumerate(R.SEEDS):
        x, f = code(k), adni / path.format(s)
        f.parent.mkdir(parents=True, exist_ok=True)
        S.save(f.parent, f.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": step, "run": "made_s450_head128_up" if k == "H" else "made"})
        if k != "S":
            size = {"H": 1.2, "T": .15, "AE": .1}[k] if world == "style" else 1.2  # strong in both where they should be level: at .15 the made-up people are too few to tell (seen in the first trial)
            step_ = lambda t, z: x + z * np.stack([(t[v].reshape(Z.N, -1) / t[v].std()) @ r.standard_normal((t[v].reshape(Z.N, -1).shape[1], 512)) for v in range(2)]).astype(np.float32)
            np.savez(o / f"style/{k}{i}.npz", clean=x, moved=step_(truth["moved"], .15), curve=step_(truth["curve"], size))
np.savez(o / "style/truth.npz", **truth)
(o / "logs/style.log").write_text("STYLE COMPLETE\n")
row = lambda n: {"step": n, "new people matched": .9}
for s in R.SEEDS:
    (o / f"curves/H_s{s}.json").write_text(json.dumps({"seed": s, "start, H and T": [.8, .8], "training": {"first": 3., "last": .1}, "how straight the head is (R2)": [.5, .5], "curve": [row(n) for n in range(0, 20001, 2000)], "T's curve": [row(20000)]}))
    (o / f"DONE_H_s{s}").write_text("made up\n")
faint = np.isin(X.NAMES, json.loads((Path(__import__("faint424").__file__).parent / "groups419.json").read_text())["groups"]["faint"])
own = Z.Z @ r.standard_normal((Z.D, 253)) / Z.D ** .5
own[:, faint] = Z.E @ r.standard_normal((6, int(faint.sum()))) / 6 ** .5
(adni / "stage418d/local").mkdir(parents=True, exist_ok=True)
np.savez(adni / "stage418d/local/own.npz", own=(own + .5 * r.standard_normal(own.shape))[Z.ROWS], size=r.standard_normal((len(Z.ROWS), 10)))
print("made", world)
