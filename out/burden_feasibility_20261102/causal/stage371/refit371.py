"""Stage 371, Part B (rules in NOTES.md and rules371b.md, written before any real code was read for it). Question 1 (Se minus T40, one scan, gentler adjustment, mean of the four family means) with everything fitted again
in 100 resamples of people. Part A's functions come from all371.py, ways323.py, bias304.py and fair344.py; only the reader is written again, because its penalty has to be chosen with all
copies of a person left out together. Group results only leave the cluster; the part files stay there.

  python refit371.py list checks|resamples                               # the tasks
  python refit371.py task NAME OUT.npz INPUT_FLAGS
  python refit371.py gate PARTS --result RESULT.json --out CHECKS.json     # the checks; exit 1 if one fails
  python refit371.py join PARTS --result RESULT.json --checks CHECKS.json --out OUT.json --text OUT.txt

A resample is held as distinct people and how often each was drawn. Least squares with those counts as weights is least squares on the copies, and with rows scaled by the square root of the
count, residual / (1 - leverage) is the error of a person's copies when all of them are left out."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import all371 as X
import both304 as B
import code_to_code as T
import fair344 as O
import pairs328 as P
import ways323 as M

F = M.F  # bias304
KINDS, VIEWS, RESAMPLES, STUDIES, TIMES = ("Se", "T40"), ("T1", "FLAIR"), 100, 20, 1.98
LIGHT = dict(zip(M.WAYS[1:], M.LIGHT))[M.GENTLE]
ASK = f"QUESTION 1; one scan; bias; {X.COUNTS}"
SAME, CONTROL, COLUMNS = 1e-6, 0.02, 5060
CHECKS = [f"original_{k}_{h}" for k in KINDS for h in VIEWS] + [f"shuffled_{w}_{h}" for w in ("original", "r000") for h in VIEWS] + ["folds_all_all"]
TASKS = {"checks": CHECKS, "resamples": [f"r{b:03d}" for b in range(RESAMPLES)]}


class Reader:
    """Part A's reader (sklearn's ridge with an intercept, then kernel ridge on its residual, both penalties chosen per column by the leave-one-out error), with counts."""

    def __init__(self, x_fit, count, x_held):
        import panel_check
        import score260

        g = score260.GRIDS["wide"]
        self.count, self.root = count, np.sqrt(count)[:, None]
        mean = count @ x_fit / count.sum()
        sd = np.sqrt(count @ (x_fit - mean) ** 2 / count.sum()) + 1e-12  # code_to_code.standardize, on the copies
        x_fit, x_held = (x_fit - mean) / sd, (x_held - mean) / sd
        self.ridge, self.alphas, self.gammas = np.array(g["ridge"]), np.array(g["alphas"]), g["gammas"]
        z = self.root * x_fit
        s, self.u = np.linalg.eigh(z @ z.T)
        self.s = np.maximum(s, 0.0)
        self.across = (x_held @ z.T) @ self.u
        self.level = count / count.sum()  # the intercept's share of the leverage
        self.kernels = []
        for w in self.gammas:
            lam, v = np.linalg.eigh(self.root * panel_check.rbf(x_fit, x_fit, w / x_fit.shape[1]) * self.root.T)
            self.kernels.append((np.maximum(lam, 0.0), v, (panel_check.rbf(x_held, x_fit, w / x_fit.shape[1]) * self.root.T) @ v))

    def errors(self, t, proj, vec, lam, penalties, level):
        """Leave-one-person-out squared error of every column under every penalty; t and proj in the scaled rows."""
        sq = vec**2
        for a in penalties:
            shrink = lam / (lam + a)
            r = t - vec @ (shrink[:, None] * proj)
            r /= (1 - level - sq @ shrink)[:, None]
            yield np.einsum("ij,ij->j", r, r)

    def predict(self, a, y):
        """Held-out predictions of the treatments a and outcomes y, both with the settings chosen for y and every penalty times LIGHT (ways323.fold_fits, "a tenth")."""
        centred = []
        for t in (a, y):
            mean = self.count @ t / self.count.sum()
            z = self.root * (t - mean)
            centred.append((z, mean, self.u.T @ z))
        z, _, proj = centred[1]
        first = self.ridge[np.argmin(np.array(list(self.errors(z, proj, self.u, self.s, self.ridge, self.level))), 0)]
        s = self.s[:, None]
        resid = z - self.u @ (s / (s + first) * proj)
        best = np.argmin(np.array([e for lam, v, _ in self.kernels for e in self.errors(resid, v.T @ resid, v, lam, self.alphas, 0.0)]), 0)
        width, penalty = best // len(self.alphas), self.alphas[best % len(self.alphas)] * LIGHT
        out = []
        for z, mean, proj in centred:
            coef = proj / (s + first * LIGHT)
            p, resid = mean + self.across @ coef, z - self.u @ (s * coef)
            for i, (lam, v, k_held) in enumerate(self.kernels):
                j = np.where(width == i)[0]
                p[:, j] += k_held @ ((v.T @ resid[:, j]) / (lam[:, None] + penalty[j]))
            out.append(p)
        return out


def folds_of(people):
    """Part A's folds, drawn over the distinct people: with everybody once they are Part A's own. Lists of positions in people."""
    return T.fold_list(len(people))


def refitted(x, count, held, a, y):
    """The bias left (columns of a and y), everything fitted on the people drawn. x, a, y: all 982; count: how often each was drawn."""
    people = np.flatnonzero(count)
    x, a, y, c, held = x[people], a[people], y[people], count[people].astype(float), held[people]
    ra, ry = a.copy(), y.copy()
    for h in folds_of(people):
        fit = np.setdiff1d(np.arange(len(people)), h)
        reader = Reader(x[fit], c[fit], x[h])
        for i in range(0, a.shape[1], COLUMNS):
            j = slice(i, i + COLUMNS)
            pa, py = reader.predict(a[fit, j], y[fit, j])
            ra[h, j] -= pa
            ry[h, j] -= py
    return F.left(c[held][None], ra[held], ry[held])[0]


def drawn_people(b, held):
    """Resample b: how often each of the people counts; the 710 and the 272 drawn apart, with replacement."""
    r, count = np.random.default_rng([371, 2, b]), np.zeros(len(held), int)
    for group in (np.flatnonzero(~held), np.flatnonzero(held)):
        count += np.bincount(r.choice(group, len(group)), minlength=len(held))
    return count


def studies(y, names, k):
    """Part A's studies, drawn on everybody before any resampling; the first k of its F.K."""
    m = (y - y.mean(0)) / y.std(0)
    pairs = [F.studies(m[:, j], x, F.K) for j, x in enumerate(names)]
    return [np.hstack([p[i][:, :k] for p in pairs]) for i in (0, 1)]


def one_person_one_fold(count):
    """From the rows as copies: the largest number of folds that one person is in, and the people drawn."""
    people = np.flatnonzero(count)
    at = np.empty(len(people), int)
    for j, f in enumerate(folds_of(people)):
        at[f] = j
    rows, fold = np.repeat(people, count[people]), np.repeat(at, count[people])
    return max(len(set(fold[rows == i])) for i in people), len(people)


def task(a):
    t0 = time.time()
    what, kind, view = (a.name.split("_") + ["", ""])[:3]
    reps, ids = {}, None
    for k in KINDS:
        reps[k], ids = X.load(a.adni, k)
    names, rows, y, held, _ = X.table(ids, a)
    y = y[:, [names.index(x) for x in X.NAMES]]
    code = lambda k, h: [P.columns(r, h)[rows].astype(np.float64) for r in reps[k].values()]
    mean = lambda v, k: v.reshape(len(X.NAMES), k).mean(1)
    once = np.ones(len(rows), int)
    if what == "folds":
        got = [one_person_one_fold(drawn_people(b, held)) for b in range(RESAMPLES)]
        saved = {"most": max(g[0] for g in got), "people": [g[1] for g in got]}
    elif what == "original":
        t = studies(y, X.NAMES, F.K)
        saved = {"bias": np.array([mean(refitted(x, once, held, *t), F.K) for x in code(kind, view)])}
    elif what == "shuffled":
        t, count = studies(y, X.NAMES, STUDIES), once if kind == "original" else drawn_people(int(kind[1:]), held)
        order = np.random.default_rng(371).permutation(len(rows))  # G4's own
        w = count[held][None].astype(float)
        saved = {"bias": np.array([mean(refitted(x[order], count, held, *t), STUDIES) for x in code("Se", view)]), "nothing": mean(F.price(w, t[0][held], t[1][held])[0], STUDIES)}
    else:
        t, count = studies(y, X.NAMES, STUDIES), drawn_people(int(what[1:]), held)
        assert one_person_one_fold(count)[0] == 1 and (count[~held].sum(), count[held].sum()) == ((~held).sum(), held.sum())
        saved = {f"{k}_{h}": np.array([mean(refitted(x, count, held, *t), STUDIES) for x in code(k, h)]) for k in KINDS for h in VIEWS} | {"people": int((count > 0).sum())}
    assert all(np.isfinite(v).all() for v in saved.values())
    np.savez(a.out, name=a.name, names=X.NAMES, **saved)
    print(f"TASK {a.name}: {time.time() - t0:.0f} s", flush=True)


def read(parts, name):
    with np.load(Path(parts) / f"{name}.npz") as d:
        assert str(d["name"]) == name and d["names"].astype(str).tolist() == X.NAMES
        return {k: d[k] for k in d.files}


def one_scan(get):
    """(runs,) per code: the mean of the four family means, T1 and FLAIR averaged."""
    return {k: sum(get(k, h) for h in VIEWS) / len(VIEWS) @ X.weights(X.COUNTS) for k in KINDS}


def gate(a):
    v = one_scan(lambda k, h: read(a.parts, f"original_{k}_{h}")["bias"])
    gap, old = float(np.median(v["T40"]) - np.median(v["Se"])), json.loads(Path(a.result).read_text())["answers"][ASK][0]
    g = {"a, gap on the original people minus Part A's": gap - old, "b, most folds one person is in": int(read(a.parts, "folds_all_all")["most"])}
    for w in ("original", "r000"):
        d = [read(a.parts, f"shuffled_{w}_{h}") for h in VIEWS]
        f = X.weights(X.COUNTS)
        g[f"c, shuffled people, {w}: bias minus nothing adjusted"] = float(np.median(sum(x["bias"] for x in d) / len(d) @ f) - d[0]["nothing"] @ f)
    ok = passed(g)
    Path(a.out).write_text(json.dumps(g))
    for k, x in g.items():
        print(f"  {k}: {x:.2e}" if k[0] != "b" else f"  {k}: {x}", "passes" if ok[k] else "FAILS", flush=True)
    return all(ok.values())


def passed(g):
    return {k: {"a": abs(x) <= SAME, "b": x == 1, "c": abs(x) <= CONTROL}[k[0]] for k, x in g.items()}


def verdict(old, gaps):
    """Part A's [gap, low, high] and the resamples' gaps -> (the interval refitted, the one that is reported, is Part A's replaced?, the word)."""
    half = TIMES * float(np.std(gaps, ddof=1))
    new = [old[0], old[0] - half, old[0] + half]
    wider = 2 * half > old[2] - old[1]
    use = new if wider else old
    return new, use, wider, X.word(use, X.LINE["bias"])


def join(a):
    g = json.loads(Path(a.checks).read_text())
    assert len(g) == 4 and all(passed(g).values()), "a check fails"
    old = json.loads(Path(a.result).read_text())["answers"][ASK]
    gaps, fixed = [], []
    for b in range(RESAMPLES):
        d = read(a.parts, f"r{b:03d}")
        v = one_scan(lambda k, h: d[f"{k}_{h}"])
        gaps.append(float(np.median(v["T40"][O.AGAIN[b]]) - np.median(v["Se"][O.AGAIN[b]])))  # fair344.drawn: the same runs' places for both codes
        fixed.append(float(np.median(v["T40"]) - np.median(v["Se"])))
    new, use, wider, word = verdict(old, gaps)
    f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    lines = ["CHECKS " + "; ".join(f"{k} {x:.1e}" for k, x in g.items()), f"PART A {f(old)}  {X.word(old, X.LINE['bias'])}", f"REFITTED IN {RESAMPLES} RESAMPLES {f(new)}",
             f"  SD {np.std(gaps, ddof=1):.4f} (people alone, the runs as they are: {np.std(fixed, ddof=1):.4f}); the resamples' mean gap {np.mean(gaps):+.4f}",
             f"THE INTERVAL IS {'WIDER: IT REPLACES' if wider else 'NOT WIDER: IT LEAVES'} PART A'S", f"QUESTION 1 {f(use)}  {word}"]
    Path(a.out).write_text(json.dumps({"checks": g, "part A": old, "refitted": new, "reported": use, "wider": wider, "word": word, "gaps": gaps, "gaps, runs as they are": fixed}))
    Path(a.text).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("which", choices=TASKS)
    t = sub.add_parser("task")
    t.add_argument("name")
    t.add_argument("out")
    for flag in B.FLAGS:
        t.add_argument(flag, required=True)
    for cmd in ("gate", "join"):
        q = sub.add_parser(cmd)
        q.add_argument("parts")
        for flag in ("--result", "--out") + (("--checks", "--text") if cmd == "join" else ()):
            q.add_argument(flag, required=True)
    a = p.parse_args()
    if a.cmd == "gate":
        raise SystemExit(0 if gate(a) else 1)
    {"list": lambda a: print("\n".join(TASKS[a.which])), "task": task, "join": join}[a.cmd](a)


if __name__ == "__main__":
    main()
