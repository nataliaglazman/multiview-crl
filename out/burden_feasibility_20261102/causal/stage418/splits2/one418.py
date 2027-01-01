"""Stage 418, attempt E (rules: RULES_G.md): one straight-line layer with the contrastive loss, on pattern scores. Processor only.
  python one418.py quick|first --adni A --out O                    stage 355's scans
  python one418.py fresh --which 8|5|10 --adni A --out O --draws F    the draws of RULES_E.md (F: their folder)
  python one418.py rule --adni A --out O --first FOLDER_OF_D [--draws F]      group results only"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import layers409 as L
import levels418 as V
import look418 as K
import predict418 as P
import spots355 as S

VIEWS, STARTS, WIDE = L.VIEWS, (1, 2, 3), 512
KIND = {"E1": "one layer, three levels", "E2": "one layer, equal spread"}


def scaled(s, n):
    s = s.float()
    return s / (s[:n] ** 2).sum(1).mean().sqrt()


def code(z):
    z = z - z.mean(0)
    return F.normalize(z / (z.pow(2).mean(0).sqrt() + 1e-4), dim=1)


def top1(a, b):
    m, t = code(a) @ code(b).T, torch.arange(len(a))
    return float(((m.argmax(0) == t).float().mean() + (m.argmax(1) == t).float().mean()) / 2)


def train(x, n, seed, crowd, steps=3000, batch=32):
    """x: the two scan types' scores. Returns the layers at the start and at the end, and notes."""
    g = torch.Generator().manual_seed(seed)
    w = [(torch.randn(q.shape[1], WIDE, generator=g) * .01).requires_grad_() for q in x]
    start, t = [q.detach().clone() for q in w], torch.tensor(np.log(10.0), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.SGD([{"params": w, "lr": 1.0}, {"params": [t], "lr": .01}], momentum=.9)
    target, losses = torch.arange(batch), []
    pick = lambda: torch.randint(n, (batch,), generator=g)
    for _ in range(steps):
        i = torch.randperm(n, generator=g)[:batch]
        a, b = (code((q[i] + (q[pick()] - q[pick()] if crowd else 0)) @ m) for q, m in zip(x, w))
        s = t.exp().clamp(max=100) * a @ b.T
        loss = (F.cross_entropy(s, target) + F.cross_entropy(s.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        L.stop("the loss is not finite")
    w = [q.detach() for q in w]
    z = [q @ m for q, m in zip(x, w)]
    new = [q[n:] for q in z]
    few = [top1(new[0][i:i + 32], new[1][i:i + 32]) for i in range(0, len(new[0]) - 31, 32)] or [top1(*new)]
    size = []
    for q in z:
        lam = torch.linalg.eigvalsh(torch.cov(q[:n].T.double()))
        size.append(float(lam.sum() ** 2 / (lam**2).sum()))
    return start, w, {"loss, first and last 100 steps": [float(np.mean(losses[:100])), float(np.mean(losses[-100:]))], "right partner of 32, new people": float(np.mean(few)), "right partner of all new people": top1(*new), "directions": size, "factor": float(t.detach().exp().clamp(max=100))}


def arms(r, scans, n, out, first, few=False):
    vox, shape, k0, steps = K.flat(scans), scans[0].shape[1:], 8 if few else 512, 20 if few else 3000
    lev = [V.levels(at, x, shape) for at, x in vox]
    if not first or few:
        s = [V.scores(x[0]) for x in lev]
        both = [s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :k0] for v in (0, 1)]
        for k in (k0, k0 // 4):
            r.add(f"fine alone, predict other {k}", [y[:, :k].numpy() for y in both])
    if not first:
        r.add("scan", [x for _, x in vox])
    s = [V.scores(np.concatenate(x, axis=1)) for x in lev]
    del lev
    r.add(f"three levels, loudest {k0}", [y[:, :k0].numpy() for y in s])
    inputs, notes = {"E1": s, "E2": [V.scores(K.equal(x)) for _, x in vox]}, {}
    del vox
    for e, x in inputs.items():
        x = [scaled(q, n) for q in x]
        for crowd in (True, False) if first else (True,):
            for seed in STARTS:
                a, b, note = train(x, n, seed, crowd, steps, 8 if few else 32)
                name = f"{KIND[e]}{'' if crowd else ', no crowd'}"
                notes[f"{name} s{seed}"] = note
                r.add(f"{name} s{seed}", [(q @ m).numpy().astype(np.float64) for q, m in zip(x, b)])
                if crowd:
                    r.add(f"{name}, start s{seed}", [(q @ m).numpy().astype(np.float64) for q, m in zip(x, a)])
                L.say(name, seed, json.dumps(note))
    (out / "notes.json").write_text(json.dumps(notes))


def quick(a):
    r = V.begin(a, few=True)
    scans = L.bank(a.adni, "32", (12, 6))
    arms(r, scans, 12, a.out / "quick", True, few=True)
    r.wait("quick")
    print("PART DONE", flush=True)


def first(a):
    r = V.begin(a)
    arms(r, L.bank(a.adni, "32"), L.N, a.out, True)
    r.wait("attempt E")
    print("PART DONE", flush=True)


def fresh(a):
    V.settings(a.which)
    spot = json.loads((a.draws / f"place{a.which}.json").read_text())
    n, volume, own, amount = S.people_of(a.adni)
    if n != L.N:
        L.stop("another number of training people")
    K.N_FIT, out = n, a.out / f"fresh{a.which}"
    (out / "arms").mkdir(parents=True, exist_ok=True)
    scans = [S.Scans(a.adni, spot, a.draws / f"draw{a.which}", v, amount).planted(S.MOST)[0] for v in VIEWS]
    r = K.Reader(out, volume, own, n)
    arms(r, scans, n, out, False)
    r.wait(f"fresh draw, {a.which} mm")
    print("PART DONE", flush=True)


def judge(y, pred, r2, fake, bad, where, words):
    lines, res = [], {}
    for e, kind in KIND.items():
        runs, old = [f"{kind} s{s}" for s in STARTS], [f"{kind}, start s{s}" for s in STARTS]
        if not max(fake[q] for q in runs) < .05:
            bad.append(f"{where}: shuffled amounts are read by {e}")
        mean = [float(np.mean([r2[q][v] for q in runs])) for v in (0, 1)]
        rng, gain = np.random.default_rng(418), {}
        who = [np.arange(len(y))] + [rng.integers(len(y), size=len(y)) for _ in range(2000)]
        for v in VIEWS:
            d = [np.mean([L.r2(y[w], pred[p][v][w, 0]) - L.r2(y[w], pred[q][v][w, 0]) for p, q in zip(runs, old)]) for w in who]
            gain[v] = [float(d[0]), *map(float, np.percentile(d[1:], [2.5, 97.5]))]
        res[e] = {"word": words(mean), "mean": mean, "against the start": gain}
        lines.append(f"ATTEMPT {e} ({kind}), {where}: {words(mean)}; T1 {mean[0]:.3f}, FLAIR {mean[1]:.3f}; training adds to T1? {'YES' if gain['t1'][1] > 0 else 'NOT SHOWN'}: {V.f3(gain['t1'])}; FLAIR {V.f3(gain['flair'])}")
    return lines, res


def rule(a):
    lines, res, bad = [], {}, []
    if (a.out / "notes.json").exists():   # always there in the job, which runs this part first
        _, own, _ = L.people(a.adni)
        y, pred, r2, fake = V.table(a.out, own)
        _, _, before, _ = V.table(a.first, own)
        d1 = "three levels, loudest 512"
        gap = max(abs(p - q) for p, q in zip(r2[d1], before[d1]))
        if not gap <= .001:
            bad.append(f"D1 reads {gap:.4f} away from its first reading")
        lines, res = judge(y, pred, r2, fake, bad, "first draw", V.word)
        notes = json.loads((a.out / "notes.json").read_text())
        lines += [f"people {L.N}+{len(y)}; D1 again, gap {gap:.5f}"] + [f"  {n}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for n, x in r2.items()] + [f"  {k}: {json.dumps(v)}" for k, v in notes.items()]
        res |= {"reads": r2, "notes": notes}
    for w in V.DRAWS:
        folder = a.out / f"fresh{w}"
        if not (folder / "notes.json").exists():
            continue
        V.settings(w)
        _, _, new, _ = S.people_of(a.adni)
        y, pred, r2, fake = V.table(folder, new)
        labels = r2["scan"]
        say = lambda m: "can't tell" if min(labels) < .50 else V.word(m) if w != "8" else "CONFIRMED" if min(m) >= .40 else f"NOT CONFIRMED ({V.word(m)})"
        more, got = judge(y, pred, r2, fake, bad, f"{'FRESH DRAW' if w == '8' else 'described draw'} {w} mm", say)
        lines += more + [f"  {n}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for n, x in r2.items()]
        res[f"fresh {w}"] = got | {"reads": r2, "labels": labels}
    if bad:
        lines, res = [f"CHECK FAILS {b}" for b in bad], {"checks failed": bad}
    V.finish(a.out, "result", res, lines, bad)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "first", "fresh", "rule"))
    for f in ("--adni", "--out", "--first", "--draws"):
        q.add_argument(f, type=Path)
    q.add_argument("--which", choices=tuple(V.DRAWS))
    a = q.parse_args()
    K.free()
    for x in ("arms", "logs", "parts", "quick/arms"):
        (a.out / x).mkdir(parents=True, exist_ok=True)
    {"quick": quick, "first": first, "fresh": fresh, "rule": rule}[a.what](a)
