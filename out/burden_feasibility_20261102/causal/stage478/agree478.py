"""Stage 478 (RULES.md): how well do a person's T1 and FLAIR codes agree before and after the repair?
  python agree478.py codes | read [jobs] | gates | answer
Codes (a row a person) stay in /data/natalia/stage478; everything printed or in results/ is of groups."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = HERE.parent
sys.path[:0] = [str(HERE), str(C / "stage474"), str(C / "stage471"), str(C / "stage418/styleout")]
O, SEEDS, VIEWS = Path("/data/natalia/stage478"), (42, 1, 2), ("t1", "flair")
KINDS = ("one", "detail", "cross", "big", "plain", "autodetail", "untrained")
LABEL = {"one": "usual contrastive", "detail": "+ fine detail (LD)", "cross": "+ small matches, other scan (RC)", "big": "+ small matches, own scan", "plain": "autoencoder", "autodetail": "autoencoder + fine detail", "untrained": "untrained"}
TIED = ("one", "detail", "cross", "big")   # number j means the same in both codes
VARIANTS = {"": "as it is", "x": "NP", "xt": "NP, one trip", "t": "one trip"}
CONDITIONS = ("clean", "moved", "curve")
NETS = [(k, s) for k in KINDS for s in SEEDS]


# ---- codes
def network(kind, seed, view):
    import align474 as M
    import torch
    import warm

    if kind != "autodetail":
        return M.network(kind, seed, view)
    s, p = torch.load(O / f"nets/{kind}_{seed}.pt", map_location="cpu"), "encoder." if view == "t1" else "encoder_v1."
    assert s["step"] == 20000
    net = warm.FlatEncoder(1, 96, 512)
    net.load_state_dict({k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)})
    return net.net.eval()


def codes():
    """Scans as they are, moved and with changed brightness (stage 420's random numbers); then stage 471's NP: directions from 500 of the training people on this PC, three changed copies each."""
    import look471 as L   # first: it adds the folders of the others
    import warm           # second: adni439 brings in a folder with an older module of this name

    assert hasattr(warm, "FlatEncoder")
    import adni439
    import styleout418 as Y
    import style420
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    p, at = L.rows_of()
    use = np.load(L.L / "scan_rows.npy")
    train = np.flatnonzero(use < len(adni439.ids()[0][0]))
    chosen = np.sort(np.random.default_rng(0).choice(train, 500, replace=False))
    truth = {k: x[:, p["rows"]] for k, x in L.truths().items()}
    print(len(at), "people read,", len(train), "training people for NP", flush=True)
    made, taken = {n: {} for n in NETS}, {}
    for v, view in enumerate(VIEWS):
        bank, nets = np.load(L.L / f"scan_{view}.npy", mmap_mode="r"), {n: network(*n, view).cuda() for n in NETS}
        got = {n: {c: np.empty((len(at), 512), np.float32) for c in CONDITIONS} | {"base": np.empty((len(train), 512), np.float32), "copies": np.empty((500, 3, 512), np.float32)} for n in NETS}
        card = lambda rows: torch.from_numpy(np.asarray(bank[rows], np.float32)).cuda()[:, None]
        rng = np.random.default_rng([471, 31, v])
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = card(at[j])
                scans = {"clean": x, "moved": warm.jitter(x, L.SHIFT, L.TURN, L.Given(truth["moved"][v, j])), "curve": style420.curve(x, np.exp(truth["curve"][v, j]))}
                for n, net in nets.items():
                    for c, y in scans.items():
                        got[n][c][j] = net(y).cpu().numpy()
            for i in range(0, len(train), 16):
                x = card(train[i:i + 16])
                for n, net in nets.items():
                    got[n]["base"][i:i + 16] = net(x).cpu().numpy()
            for m in range(3):
                for i in range(0, 500, 16):
                    rows = chosen[i:i + 16]
                    x = warm.jitter(style420.curve(card(rows), np.exp(rng.uniform(-L.POWER, L.POWER, len(rows)))), L.SHIFT, L.TURN, rng)
                    for n, net in nets.items():
                        got[n]["copies"][i:i + 16, m] = net(x).cpu().numpy()
        for n, g in got.items():
            b = g["base"].astype(np.float64)
            mean, sd = b.mean(0), b.std(0) + 1e-12
            d, e, _ = Y.style_directions((b - mean) / sd, (g["copies"] - mean) / sd)
            clean = lambda x: (lambda z: z - (z @ d) @ e)((x - mean) / sd)
            for c in CONDITIONS:
                made[n].setdefault(c, []).append(g[c])
                made[n].setdefault(c + "x", []).append(clean(g[c]).astype(np.float32))
            taken.setdefault(f"{n[0]}_{n[1]}", []).append([d.shape[1], float(1 - clean(g["base"]).var(0).sum() / 512)])
            np.savez(O / f"local/raw_{n[0]}_{n[1]}_{view}.npz", base=g["base"], copies=g["copies"])
        print(view, "done", flush=True)
    np.savez(O / "local/truth.npz", **truth)
    for (k, s), x in made.items():
        assert all(np.isfinite(y).all() for z in x.values() for y in z)
        for t in ("", "x"):
            np.savez(O / f"local/{k}{t}_{s}.npz", **{c: np.stack(x[c + t]) for c in CONDITIONS})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/taken_out.json").write_text(json.dumps(taken))
    print("CODES DONE", flush=True)


# ---- readings
def trip(step, codes, much=1., shared=False):
    """Stage 474's step (each direction times its squared agreement, `much` trips) on any codes in the step's own scale."""
    w = np.minimum(step.rho, 1) ** (2 * much)
    return [(c @ step.scores[v] * w) @ step.patterns[0 if shared else v] for v, c in enumerate(codes)]


def folds_of(kind, seed, variant, p):
    """Five times (one a fold): {condition: [T1's code, FLAIR's]}; and the two codes of clean scans in the same numbers."""
    import align474 as M

    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/{kind}{'x' if 'x' in variant else ''}_{seed}.npz") as d:
        code = {c: d[c].astype(np.float64) for c in CONDITIONS}
    ends = [(code["clean"][v][train].mean(0), code["clean"][v][train].std(0) + 1e-12) for v in range(2)]
    z = {c: [(x[v] - ends[v][0]) / ends[v][1] for v in range(2)] for c, x in code.items()}
    if "t" not in variant:
        return [z] * 5, [z["clean"]] * 5
    steps = [M.Step(z["clean"], train, np.intersect1d(new, fit)) for fit, _ in p.folds]
    made = [{c: trip(s, x) for c, x in z.items()} for s in steps]
    assert max(np.abs(a - b).max() for a, b in zip(made[0]["clean"], steps[0].change("trip", 1))) < 1e-9
    return made, [trip(s, z["clean"], .5, shared=True) for s in steps]


def one(kind, seed, variant, p):
    import align474 as M
    import read384 as Q
    import read420 as A
    import score260

    import bias304 as F

    path = O / f"parts/{kind}_{seed}_{variant or 'as'}.npz"
    if path.exists():
        return
    w, m, train, new, n, out = F.weights(int(p.held.sum()), p.seed), A.scaled(p), np.flatnonzero(~p.held), np.flatnonzero(p.held), len(p.held), {}
    at = np.full(n, -1)
    at[new] = np.arange(len(new))
    made, same = folds_of(kind, seed, variant, p)
    far, quoted, numbers = np.empty((2, 2, 2, len(new))), np.empty((2, 2, len(new))), []
    for (fit, o), c, s in zip(p.folds, made, same):
        t, a = np.intersect1d(new, o), np.intersect1d(new, fit)
        far[..., at[t]] = M.agreement(c["clean"], a, t)
        x = [M.scaled(y, train) for y in c["clean"]]
        for v in range(2):   # from scan v to the other
            g = M.guess(x[v], x[1 - v], train, t)
            quoted[v][:, at[t]] = ((x[1 - v][t] - g) ** 2).sum(1), ((x[1 - v][t] - x[1 - v][new].mean(0)) ** 2).sum(1)
        q = [M.scaled(y, a)[t] for y in s]
        numbers.append([np.corrcoef(i, j)[0, 1] for i, j in zip(q[0].T, q[1].T)])
    out["agree"], out["quoted"], out["number by number, in folds"] = far, quoted, np.mean(numbers, 0)
    if "t" not in variant:   # as stage 474 did it: over all new people at once
        q = [M.scaled(y, train)[new] for y in same[0]]
        out["number by number"] = np.array([np.corrcoef(i, j)[0, 1] for i, j in zip(q[0].T, q[1].T)])
    k = [np.stack([M.gram(c["clean"][v], fit) for (fit, _), c in zip(p.folds, made)]) for v in range(2)]
    for how, g, wide in (("side", k[0] + k[1], 1024), ("T1", k[0], 512), ("FLAIR", k[1], 512)):
        out[how] = M.reading(p, w, m, g, wide)
    grid = score260.GRIDS["wide"]
    with np.load(O / "local/truth.npz") as d:
        truth = {c: d[c].astype(np.float64) for c in ("moved", "curve")}
    for change in ("moved", "curve"):
        reads = []
        for v in range(2):
            target = truth[change][v].reshape(n, -1)
            target = (target - target.mean(0)) / target.std(0)
            g = np.stack([M.gram(c[change][v], fit) for (fit, _), c in zip(p.folds, made)])
            reads.append((1 - F.unread(w, target[p.held], A.predicted(p, g, np.full(5, 512.0), target)[p.held])).mean(1))
        out[f"{change}|read"] = np.stack(reads)
        pred = np.zeros(m.shape)
        for (fit, o), c in zip(p.folds, made):   # the reader learned on unchanged scans, used on changed ones
            g = 0
            for v in range(2):
                both = np.vstack([c["clean"][v], c[change][v]])
                both = (both - both[fit].mean(0)) / (both[fit].std(0) + 1e-12)
                g = g + both @ both.T
            pred[o], *_ = score260.kprime_columns(Q.kernel_of(g, 1024.0, fit, n + o, grid), m[fit], grid["ridge"])
        out[f"{change}|measures"] = F.unread(w, m[p.held], pred[p.held])
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(path, **out)
    print("READ", kind, seed, variant or "as it is", flush=True)


def read(jobs):
    from joblib import Parallel, delayed

    import agree478 as me
    import look471 as L

    p = L.people()
    order = [(k, s, v) for v in ("", "x", "xt", "t") for k, s in NETS]
    Parallel(n_jobs=jobs)([delayed(me.one)(*n, p) for n in order])
    print("READ DONE", flush=True)


# ---- the answer
class Numbers:
    def __init__(self):
        import look471 as L
        import read420 as A

        import bias304 as F

        p = L.people()
        self.over, self.w = A.over, F.weights(int(p.held.sum()), p.seed)
        groups, gw = A.P.groups_of()
        self.gw = gw[:253, groups.index(A.MAIN)]
        self.z = {(k, s, v): dict(np.load(O / f"parts/{k}_{s}_{v or 'as'}.npz")) for k, s in NETS for v in VARIANTS}

    def r2(self, x):
        return 1 - (self.w @ x[0]) / (self.w @ x[1])

    def get(self, what, kind, variant=""):
        """(3 copies, 1 + 1,000 draws of people)"""
        out = []
        for s in SEEDS:
            z = self.z[kind, s, variant]
            if what in ("agreement", "64 directions"):
                out.append(np.mean([self.r2(z["agree"][int(what != "agreement"), v]) for v in range(2)], 0))
            elif what in ("quoted", "quoted back"):
                out.append(self.r2(z["quoted"][int(what != "quoted")]))
            elif what in ("brightness", "position"):
                out.append(z[{"brightness": "curve", "position": "moved"}[what] + "|read"].mean(0))
            else:
                out.append(1 - z[{"moved scans": "moved|measures", "changed brightness": "curve|measures"}.get(what, what)] @ self.gw)
        return np.stack(out)

    def full(self, what, kind, variant=""):
        x = self.get(what, kind, variant)
        return *(float(v) for v in self.over(x)), x[:, 0].tolist()

    def minus(self, what, a, b):
        x = self.get(what, *a) - self.get(what, *b)
        return *(float(v) for v in self.over(x)), x[:, 0].tolist()

    def numbers(self, kind, variant=""):
        name = "number by number" if "t" not in variant else "number by number, in folds"
        return float(np.mean([np.median(self.z[kind, s, variant][name]) for s in SEEDS]))


def gates(n):
    """Rules, checks 1 and 2. Returns what fails."""
    r, m = (json.loads((C / f"stage474/results/{f}.json").read_text()) for f in ("result", "more"))
    bad, seen = [], []

    def check(name, value, want, within):
        seen.append((name, value, want))
        if not abs(value - want) <= within:
            bad.append(f"{name}: {value:.4f}, saved {want:.4f}")

    for k in ("one", "detail", "cross", "big", "plain", "untrained"):
        for what, key in (("agreement", "agreement"), ("side", "reading"), ("quoted", "A"), ("quoted back", "A_back")):
            check(f"{k} {what}", n.get(what, k)[:, 0].mean(), r[k][key][0], .002)
        if k in TIED:
            check(f"{k} number by number", n.numbers(k), r[k]["number_by_number"], .005)
        if f"{k}|1" in m:
            check(f"{k} one trip, agreement", n.get("agreement", k, "t")[:, 0].mean(), m[f"{k}|1"]["agreement"][0], .002)
            check(f"{k} one trip, reading", n.get("side", k, "t")[:, 0].mean(), m[f"{k}|1"]["reading"][0], .002)
    check("autoencoder + fine detail, reading (cluster)", n.get("side", "autodetail")[:, 0].mean(), .310, .005)
    old, now = json.loads((C / "stage471/results/taken_out.json").read_text()), json.loads((HERE / "results/taken_out.json").read_text())
    for k in ("one", "plain", "big"):
        for s in SEEDS:
            if [x[0] for x in now[f"{k}_{s}"]] != old[f"{k}_{s}"]:
                bad.append(f"NP takes other directions out of {k} {s} than in stage 471")
    for what, want, within in (("side", .319, .005), ("brightness", .068, .03), ("position", .002, .02)):
        check(f"LD after NP, {what} (cluster)", n.get(what, "detail", "x")[:, 0].mean(), want, within)
    for what, want in (("brightness", .605), ("position", .260)):
        check(f"usual, {what}", n.get(what, "one")[:, 0].mean(), want, .002)
    return bad, seen


f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] ({' '.join(f'{x:+.3f}' for x in v[3])})"


def show_gates():
    n = Numbers()
    bad, seen = gates(n)
    print("\n".join(f"  {a}: {b:.4f} (saved {c:.4f})" for a, b, c in seen))
    print("GATES " + ("FAIL: " + "; ".join(bad) if bad else "PASS"))


def answer():
    import words478 as W

    n = Numbers()
    bad, _ = gates(n)
    if bad:
        raise SystemExit("GATES FAIL, nothing is read: " + "; ".join(bad))
    lines, out = ["GATES PASS", "", "network, variant | agreement, new people | as quoted (training people in the fit) | 64 directions | number by number | 253 measures: both, T1, FLAIR | brightness | position | on moved scans"], {}
    for k in KINDS:
        for v in VARIANTS:
            r = {what: n.full(what, k, v) for what in ("agreement", "quoted", "quoted back", "64 directions", "side", "T1", "FLAIR", "brightness", "position", "moved scans", "changed brightness")}
            r["number by number"] = n.numbers(k, v) if k in TIED else None
            out[f"{k}|{v}"] = r
            nn = f"{r['number by number']:.2f}" if k in TIED else "-"
            lines.append(f"  {LABEL[k]:33s} {VARIANTS[v]:13s} {f(r['agreement'])} | {r['quoted'][0]:.3f} | {r['64 directions'][0]:.3f} | {nn} | {f(r['side'])}, {r['T1'][0]:.3f}, {r['FLAIR'][0]:.3f} | {r['brightness'][0]:.3f} | {r['position'][0]:.3f} | {r['moved scans'][0]:.3f}")
    usual = ("one", "")
    for k in ("detail", "cross", "big", "autodetail"):
        d1, d2 = n.minus("agreement", (k, "x"), usual), n.minus("agreement", (k, "x"), (k, ""))
        d3 = {what: n.minus(what, (k, "xt"), usual) for what in ("agreement", "side", "brightness")}
        where = (n.get("position", k, "xt")[:, 0].mean(), n.get("position", *usual)[:, 0].mean())
        word3, why = W.both(d3["agreement"], d3["side"], d3["brightness"], where)
        out[f"questions {k}"] = {"1": [W.agrees(d1), d1], "2": [W.raised(d2), d2], "3": [word3, why, d3, [float(x) for x in where]]}
        rule = "" if k in ("detail", "cross") else " (described)"
        lines += ["", f"{LABEL[k]}{rule}", f"  1. agreement after NP minus the usual network's: {g(d1)} -> {W.agrees(d1)}", f"  2. what NP does to agreement: {g(d2)} -> {W.raised(d2)}",
                  f"  3. after NP and one trip, against the usual network: agreement {g(d3['agreement'])}; reading {g(d3['side'])}; brightness {g(d3['brightness'])}; position {where[0]:.3f} against {where[1]:.3f} -> {word3}{' (' + ', '.join(why) + ')' if why else ''}"]
    lines += ["", "described: both sides with the same steps (this network minus the usual one, both after NP and one trip)"]
    for k in ("detail", "cross", "big"):
        a = {what: n.minus(what, (k, "xt"), ("one", "xt")) for what in ("agreement", "side")}
        out[f"same steps {k}"] = a
        lines.append(f"  {LABEL[k]}: agreement {g(a['agreement'])}; reading {g(a['side'])}")
    lines += ["", "described: reading on moved scans, minus the usual network as it is"]
    for k in ("detail", "cross", "big"):
        for v in VARIANTS:
            d = n.minus("moved scans", (k, v), usual)
            out[f"moved {k}|{v}"] = d
            lines.append(f"  {LABEL[k]:33s} {VARIANTS[v]:13s} {g(d)}")
    taken = json.loads((HERE / "results/taken_out.json").read_text())
    lines += ["", "directions taken out of 512 (T1, FLAIR; three copies) and their share of the spread between people"]
    lines += [f"  {LABEL[k]:33s} " + "; ".join(f"{taken[f'{k}_{s}'][0][0]}, {taken[f'{k}_{s}'][1][0]}" for s in SEEDS) + f"; {np.mean([x[1] for s in SEEDS for x in taken[f'{k}_{s}']]):.1%}" for k in KINDS]
    (HERE / "results/answer.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import agree478 as me

    a = sys.argv[1]
    {"codes": me.codes, "read": lambda: me.read(int((sys.argv[2:] or [6])[0])), "gates": me.show_gates, "answer": me.answer}[a]()
