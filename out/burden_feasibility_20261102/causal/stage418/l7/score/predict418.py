"""Stage 418, attempt C (rules: AMENDMENT.md): a straight-line code that predicts the other scan at equal spread. Processor only.
  python predict418.py quick|c|rule|test --adni A --out O --first FIRST_JOB_FOLDER"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import layers409 as L
import look418 as K

VIEWS, KS = L.VIEWS, (512, 256, 128, 64)
MAIN, CONTROL, SAME = "predict other 512", "predict other, partners shuffled 512", "equal patterns512"


def learn(s, t, n):
    """(numbers -> code directions, best first; the chosen step of the penalty). s, t: training people x numbers, centred."""
    u, d, vt = torch.linalg.svd(s, full_matrices=False)
    on = d > 1e-7 * d[0]
    u, d, vt = u[:, on], d[on], vt[on]
    ut, errs, steps = u.T @ t, [], torch.logspace(-5, 2, 15, dtype=torch.float64) * d[0] ** 2
    for l in steps:
        h = d**2 / (d**2 + l)
        errs.append(float((((t - (u * h) @ ut) / (1 - (u**2 @ h) - 1 / n)[:, None]) ** 2).sum()))
    i = int(np.argmin(errs))
    w = vt.T @ ((d / (d**2 + steps[i]))[:, None] * ut)
    _, _, dirs = torch.linalg.svd(s @ w, full_matrices=False)
    return w @ dirs.T, i, 1 - errs[i] / float((t**2).sum())


def run(adni, out, few):
    volume, own, everyone = L.people(adni)
    rows, n = (np.r_[:12, L.N:L.N + 6], 12) if few else (slice(None), L.N)
    K.N_FIT = n
    r = K.Reader(out / "quick" if few else out, volume[rows], own[rows], n, keep=not few)
    p, notes = {}, {}
    for view, (at, x) in zip(VIEWS, K.flat(L.bank(adni, "32", (12, 6) if few else None))):
        brain, mean, sd = K.spreads(x)
        z = K.equal(x)
        q = K.patterns(z)
        if not few:
            np.savez(out / f"maps_{view}.npz", voxels=at, brain=brain, mean=mean, spread=sd, least_spread=np.percentile(sd, K.LOW), cut=K.CUT, mean_after=z[:n].mean(0, dtype=np.float64), patterns=q["patterns"].numpy(),
                     variance=(q["numbers"][:n].double() ** 2).mean(0).numpy(), weights=q["weights"].numpy(), scale=q["scale"])
        p[view] = q["numbers"].double()
        L.say(f"{view}: {len(brain)} brain voxels, {p[view].shape[1]} patterns")
    k0 = 8 if few else 512
    r.add(SAME, [p[v][:, :k0].numpy() for v in VIEWS])
    order = torch.from_numpy(np.random.default_rng(418).permutation(n))
    for name, who in (("predict other", slice(None)), ("predict other, partners shuffled", order)):
        codes = []
        for a, b in (VIEWS, VIEWS[::-1]):
            m, i, fits = learn(p[a][:n], p[b][:n][who], n)
            notes[f"{name}, from {a}"] = {"penalty step of 0-14": i, "share of the other scan predicted, leave-one-out": fits}
            codes.append((p[a] @ m[:, :k0]).numpy())
        for k in KS if name == "predict other" else KS[:1]:
            r.add(f"{name} {k}", [c[:, :k] for c in codes])
        L.say(name, json.dumps({k: v for k, v in notes.items() if k.startswith(name + ", from")}))
    r.wait("attempt C")
    if not few:
        (out / "notes.json").write_text(json.dumps(notes))
    L.say("PART DONE")


def rule(adni, out, first):
    _, own, _ = L.people(adni)
    y, wrong, pred, bad = own[L.N:], L.shuffled(own)[L.N:], {}, []

    def get(folder, name):
        out = []
        for v in VIEWS:
            with np.load(folder / f"arms/{name.replace(' ', '_')}_{v}.npz") as z:
                out.append(z["folds"][L.N:])
        return out

    names = [f"predict other {k}" for k in KS] + [CONTROL, SAME]
    pred = {a: get(out, a) for a in names}
    r2 = {a: [float(L.r2(y, p[:, 0])) for p in pred[a]] for a in names}
    fake = {a: [float(L.r2(wrong, p[:, 1])) for p in pred[a]] for a in names}
    gap = max(abs(a - float(L.r2(y, p[:, 0]))) for a, p in zip(r2[SAME], get(first, SAME)))
    if not gap <= .001:
        bad.append(f"the 512 loudest patterns read {gap:.4f} away from the first job")
    if not max(fake[MAIN]) < .05:
        bad.append("shuffled amounts are read")
    lines = [f"CHECK FAILS {b}" for b in bad] + [f"people {L.N}+{len(y)}; gap to the first job {gap:.5f}; shuffled amounts, highest {max(map(max, fake.values())):.3f}"]
    res = {"checks failed": bad}
    if not bad:
        t1, flair = r2[MAIN]
        word = "HOLDS" if min(t1, flair) >= .40 else "IN PART" if flair >= .40 else "NO"
        rng = np.random.default_rng(418)
        who = [rng.integers(len(y), size=len(y)) for _ in range(2000)]
        diff = {v: [r2[MAIN][i] - r2[SAME][i], *map(float, np.percentile([L.r2(y[w], pred[MAIN][i][w, 0]) - L.r2(y[w], pred[SAME][i][w, 0]) for w in who], [2.5, 97.5]))] for i, v in enumerate(VIEWS)}
        res.update({"C": word, "reads": r2, "shuffled": fake, "against the 512 loudest patterns": diff, "notes": json.loads((out / "notes.json").read_text())})
        lines += [f"ATTEMPT C, 512 numbers that predict the other scan: {word}; T1 {t1:.3f}, FLAIR {flair:.3f}"] + [f"against the 512 loudest patterns, {v}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" for v, d in diff.items()]
        lines += [f"{a}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for a, x in r2.items()] + [f"{k}: {json.dumps(v)}" for k, v in res["notes"].items()]
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + ("\nRULE STOPS" if bad else "\nRULE DONE"), flush=True)


def test():
    """The shortcut against real refits, and a quiet thing in S that is loud in T comes first."""
    rng = np.random.default_rng(0)
    n, z = 60, rng.standard_normal((60, 3))
    s = z @ np.diag([.3, 3, 3]) @ np.linalg.qr(rng.standard_normal((40, 3)))[0].T + .1 * rng.standard_normal((n, 40))
    t = 3 * z[:, :1] @ rng.standard_normal((1, 30)) + .1 * rng.standard_normal((n, 30))
    s, t = s - s.mean(0), t - t.mean(0)
    m, i, fits = learn(torch.from_numpy(s), torch.from_numpy(t), n)
    l, far = np.logspace(-5, 2, 15)[i] * np.linalg.svd(s, compute_uv=False)[0] ** 2, 0
    for j in range(n):
        k = np.delete(np.arange(n), j)
        a, b = s[k].mean(0), t[k].mean(0)
        w = np.linalg.solve((s[k] - a).T @ (s[k] - a) + l * np.eye(40), (s[k] - a).T @ (t[k] - b))
        far += ((t[j] - b - (s[j] - a) @ w) ** 2).sum()
    code = s @ m.numpy()[:, 0]
    print("leave-one-out", fits, 1 - far / (t**2).sum(), "first number against the quiet thing", abs(np.corrcoef(code, z[:, 0])[0, 1]))
    assert abs(fits - (1 - far / (t**2).sum())) < 1e-8 and abs(np.corrcoef(code, z[:, 0])[0, 1]) > .9


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "c", "rule", "test"))
    for f in ("--adni", "--out", "--first"):
        q.add_argument(f, type=Path)
    a = q.parse_args()
    K.free()
    if a.what == "test":
        test()
    else:
        for x in ("arms", "logs", "parts", "quick/arms"):
            (a.out / x).mkdir(parents=True, exist_ok=True)
        rule(a.adni, a.out, a.first) if a.what == "rule" else run(a.adni, a.out, a.what == "quick")
