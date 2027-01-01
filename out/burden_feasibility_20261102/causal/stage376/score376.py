"""Stage 376 (rules in causal/stage376/NOTES.md, frozen before any bias number of a joined code): bias left by region codes side by side, over all 253 FreeSurfer measures.
Stage 371's test (all371.py, ways323.estimate), unchanged. Nothing is trained. Group results only: no subject ID, no per-person value.

  python score376.py list first|rest                                     # parts: CODE HOW CHUNK; "first" is what the checks need
  python score376.py files --adni DIR                                    # check 1
  python score376.py madeup OUT.npz --second K --run S                   # check 3, one of its twelve parts
  python score376.py madejoin OUT.json --dir DIR
  python score376.py score OUT.npz --kind K --how H --chunk I INPUT_FLAGS
  python score376.py checks OUT.json --parts DIR --adni DIR --madeup F   # checks 1 to 4; exit 1 if one fails
  python score376.py join OUT.json --parts DIR --checks F
  python score376.py rule OUT.json --checks F --again F [--out TXT]
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import all371 as X
import both304 as B
import fair344 as O
import one339 as N
import pairs328 as P
import score305 as S
import ways323 as M

CODES = json.loads(Path(__file__).with_name("codes376.json").read_text())
FILES, UNITS = CODES["files"], CODES["units"]
ARMS = ("F", "FF", "FS", "FV", "FSV", "FFF", "FL")
SHUFFLES = tuple(f"FX{i}" for i in range(5))
LONE = X.LONE = ("FFF", *SHUFFLES)  # one run: people alone are drawn again
FIRST = [(k, h, i) for k in ("F", *SHUFFLES) for h in X.HOWS for i in range(X.CHUNKS)]
REST = [(k, h, i) for ks in (("FF", "FS"), ("FV", "FFF", "FL", "FSV")) for k in ks for h in X.HOWS for i in range(X.CHUNKS)]
LINE, SAME, NOISE, SHUFFLED, RULE = 0.02, 1e-6, 0.005, 0.01, 0.04
MAIN = "FF - FS"
PAIRS = {MAIN: ("FF", "FS"), "F - FS": ("F", "FS"), "F - FF": ("F", "FF"), "F - FV": ("F", "FV"), "FF - FV": ("FF", "FV"), "FFF - FSV": ("FFF", "FSV"), "FFF - FL": ("FFF", "FL"), "FS - FSV": ("FS", "FSV")}
NAMES = {"F": "16 big regions, one copy", "FF": "big + a second copy of big", "FS": "big + small regions cut to 512", "FV": "big + public features", "FSV": "big + small + public", "FFF": "three copies of big (one run)",
         "FL": "big + small regions at full length"}
SINGLE = {"12 medial temporal measures": S.GROUPS["medial temporal"], "hippocampus volume, left and right": ("ST29SV", "ST88SV"), "ventricles": S.GROUPS["ventricles"], "lesion load": (B.LESION,)}
SETS = (*X.GROUPS, *SINGLE)
WHAT = ("bias", "usual", "reading")


def files_cmd(a):
    ids = None
    for kind, runs in FILES.items():
        for f, sha in runs:
            path = Path(a.adni) / f
            got = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            if got != sha:
                raise SystemExit(f"CHECK 1 FAILS: {f} is {got}, not {sha}")
            with np.load(path) as d:
                here = [d[x].astype(str).tolist() for x in ("ids_train", "ids_val", "ids_test")]
                ids = ids or here
                if here != ids or d["code_train"].shape[2] != UNITS[kind]:
                    raise SystemExit(f"CHECK 1 FAILS: {f} holds other people, another order or another width")
    print("CHECK 1 passes:", sum(map(len, FILES.values())), "code files are the named ones, the same people in the same order", flush=True)


def load(adni, kind):
    import adni_anchors as A

    reps, ids = A.representations({f"{kind}_{i}": str(Path(adni) / f) for i, (f, _) in enumerate(FILES[kind])}, {}, [], None)
    assert all(r[1] == UNITS[kind] == r[3].shape[2] == r[4].shape[2] for r in reps.values()), "another width"
    return reps, ids


def score_cmd(a):
    t0 = time.time()
    reps, ids = load(a.adni, "F" if a.kind in SHUFFLES else a.kind)
    names, rows, y, held, seed = X.table(ids, a)
    want = X.chunk_of("bias", a.chunk)
    y = y[:, [names.index(x) for x in want]]
    codes = {k: P.columns(r, a.how)[rows] for k, r in reps.items()}
    if a.kind in SHUFFLES:  # F of seed 42 beside the small regions of other people, shuffled within the training people and within the scored people
        s, theirs = load(a.adni, "S")
        assert all(np.array_equal(p, q) for p, q in zip(ids, theirs))
        r, order = np.random.default_rng([376, SHUFFLES.index(a.kind)]), np.arange(len(rows))
        for group in (np.flatnonzero(~held), np.flatnonzero(held)):
            order[group] = r.permutation(group)
        assert np.array_equal(held[order], held)
        codes = {a.kind: np.hstack([codes["F_0"], P.columns(s["S_0"], a.how)[rows][order]])}
    got = [M.estimate(x, y, want, held, seed) for x in codes.values()]
    np.savez(a.out, names=want, labels=list(codes), ways=M.WAYS, held=int(held.sum()), price=got[0][0], **{k: np.array([g[j] for g in got]) for j, k in ((1, "unread"), (2, "bias"), (3, "spread"))})
    print(f"PART {a.kind} {a.how} {a.chunk}: {len(want)} measures, {len(got)} runs, {int(held.sum())} new people, {time.time() - t0:.0f} s", flush=True)


# --- made-up data ----------------------------------------------------------------------------------------------------


def madeup_cmd(a):
    """982 people. Every measure depends on what the base holds and on eight signals it lacks. Second blocks: another noisy copy, the signals, pure noise."""
    t0 = time.time()
    r, n, new, q, units = np.random.default_rng(3761), 982, 272, 28, 512
    held = np.arange(n) >= n - new
    z, extra = r.standard_normal((n, 40)), r.standard_normal((n, 8))
    y = z @ r.standard_normal((40, q)) / 40**0.5 + extra @ r.standard_normal((8, q)) / 8**0.5 + 0.3 * r.standard_normal((n, q))
    block = lambda s, noise: s @ r.standard_normal((s.shape[1], units)) / s.shape[1] ** 0.5 + noise * r.standard_normal((n, units))
    base = [block(z, 1.0) for _ in range(3)]
    second = {"nothing": lambda s: [], "copy": lambda s: [base[(s + 1) % 3]], "signal": lambda s: [block(extra, 1.0)], "noise": lambda s: [r.standard_normal((n, units))]}
    names = [f"made{j}" for j in range(q)]
    blocks = {(k, s): f(s) for k, f in second.items() for s in range(3)}  # every block is drawn in every process, so all of them see the same data
    k, s = a.second, int(a.run)
    np.savez(a.out, bias=M.estimate(np.hstack([base[s], *blocks[k, s]]), y, names, held, 3762)[2][M.WAYS.index(M.GENTLE)].mean(-1))
    print(f"MADE {k} {s}: {time.time() - t0:.0f} s", flush=True)


def madejoin_cmd(a):
    mean = {k: np.array([np.load(Path(a.dir) / f"made_{k}_{s}.npz")["bias"] for s in range(3)]) for k in ("nothing", "copy", "signal", "noise")}
    gap = lambda p, q: O.ends(O.drawn(mean[p]) - O.drawn(mean[q]))
    out = {"signal against a second copy": gap("copy", "signal"), "noise against the base alone": gap("nothing", "noise"), "noise against a second copy": gap("copy", "noise"), "bias left": {k: float(np.median(v[:, 0])) for k, v in mean.items()}}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("MADE-UP DATA", "PASSES" if made_ok(out) else "FAILS", json.dumps(out, default=float), flush=True)
    return made_ok(out)


def made_ok(m):
    return word(m["signal against a second copy"]) == "less bias"


def groups_ok(g):
    """The 20 new made-up groups, run on the PC (groups376.py): lists of [gain, low, high]."""
    noise, signal = g["noise"], g["signal"]
    return len(noise) == len(signal) == 20 and abs(np.mean([v[0] for v in noise])) <= NOISE and sum(word(v) == "less bias" for v in noise) <= 1 and all(word(v) == "less bias" for v in signal)


def shuffles_ok(v):
    return len(v) == len(SHUFFLES) and np.mean([x[0] for x in v]) < SHUFFLED and sum(word(x) == "less bias" for x in v) <= 1


# --- checks and join -------------------------------------------------------------------------------------------------


def word(v):
    d, lo, hi = v
    return "less bias" if d >= LINE and lo > 0 else "no gain worth having" if hi < LINE else "can't tell"


def weights(group):
    if group in X.GROUPS:
        return X.weights(group)
    w = np.array([float(x in SINGLE[group]) for x in X.NAMES])
    assert w.sum() == len(SINGLE[group]), group
    return w / w.sum()


def value_of(parts, kind):
    v = {h: X.whole(parts, "bias", kind, h) for h in X.HOWS}
    return {"one": {x: (v["T1"][x] + v["FLAIR"][x]) / 2 for x in v["T1"]}, "side": v["side"]}


def checks_cmd(a):
    parts, family = Path(a.parts), X.weights(X.COUNTS)
    c = {"files": sum(map(len, FILES.values())), "madeup": json.loads(Path(a.madeup).read_text())}
    c["F repeats stage 371"] = {h: max(N.distance(parts / f"bias_F_{h}_{i}.npz", Path(a.adni) / CODES["saved"].format(h=h, i=i), X.KEYS) for i in range(X.CHUNKS)) for h in X.HOWS}
    c["groups"] = json.loads(Path(__file__).with_name("groups376.json").read_text())
    f, x = value_of(parts, "F"), {k: value_of(parts, k) for k in SHUFFLES}
    c["other people's small regions, gain over F seed 42"] = {s: [O.ends((f[h]["bias"][0] - x[k][h]["bias"][0]) @ family) for k in SHUFFLES] for s, h in X.SCANS.items()}
    Path(a.out).write_text(json.dumps(c, default=float))
    ok = passed(c)
    print("CHECKS", {k: v for k, v in c.items() if k not in ("madeup", "groups")}, ok, flush=True)
    return all(ok.values())


def passed(c):
    return {"1 the code files are the named ones": c["files"] == sum(map(len, FILES.values())),
            "2 F repeats stage 371's numbers": len(c["F repeats stage 371"]) == 3 and all(v <= SAME for v in c["F repeats stage 371"].values()),
            "3 made-up data: signal lowers the bias, noise does not (20 groups)": made_ok(c["madeup"]) and groups_ok(c["groups"]),
            "4 other people's small regions do not lower it": all(shuffles_ok(v) for v in c["other people's small regions, gain over F seed 42"].values())}


def join_cmd(a):
    assert all(passed(json.loads(Path(a.checks).read_text())).values()), "a check fails"
    value = {k: value_of(a.parts, k) for k in ARMS}
    price = value["F"]["one"]["price"]
    far = max(N.far(v[h]["price"], price) for v in value.values() for h in v)
    assert far <= SAME, "the bias with nothing adjusted differs between codes"
    out = {"nothing adjusted, largest distance": far, "nothing adjusted": {g: float(price[0] @ weights(g)) for g in SETS}, "answers": {}, "mean of runs": {}, "each run": {}, "codes": {}, "rule": {}, "predicted": {}}
    for scans, h in X.SCANS.items():
        for g in SETS:
            w = weights(g)
            for y in WHAT:
                sign = 1 if y == "reading" else -1
                x = {k: value[k][h][y] @ w for k in ARMS}
                for ask, (p, q) in PAIRS.items():
                    alone = p in LONE or q in LONE
                    key = f"{ask}; {scans}; {y}; {g}"
                    out["answers"][key] = O.ends(sign * (X.spread_of(x[q], alone) - X.spread_of(x[p], alone)))  # above 0: the second is better
                    out["mean of runs"][key] = O.ends(sign * (x[q].mean(0) - x[p].mean(0)))
                    if not alone:
                        out["each run"][key] = (sign * (x[q][:, 0] - x[p][:, 0])).tolist()
                for k in ARMS:
                    out["codes"][f"{k}; {scans}; {y}; {g}"] = {"value": O.ends(X.spread_of(x[k], k in LONE)), "runs": x[k][:, 0].tolist()}
        plain, new, family = (weights(g) for g in ("253, plain mean", "the other 169", X.COUNTS))
        guess = {k: price[0] * (1 - value[k][h]["reading"][:, 0]) for k in ARMS}  # (runs, 253)
        for k in ARMS:
            miss = np.abs(value[k][h]["usual"][:, 0] - guess[k])
            out["rule"][f"{k}; {scans}"] = {"all 253": float(np.median(miss @ plain)), "the other 169": float(np.median(miss @ new))}
        out["predicted"][scans] = float(np.median(guess["FF"] @ family) - np.median(guess["FS"] @ family))
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", flush=True)


def rule_cmd(a):
    c, again = (json.loads(Path(f).read_text()) for f in (a.checks, a.again))
    ok = {**passed(c), "5 both main numbers counted again by separate code": bool(again["agrees"])}
    f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
    lines = ["CHECKS"] + [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    lines += [f"  F against stage 371: largest distance {max(c['F repeats stage 371'].values()):.1e}", *(f"  other people's small regions, {s}, five shuffles: {'; '.join(f(x) for x in v)}; mean {np.mean([x[0] for x in v]):+.4f}" for s, v in list(c.values())[-1].items()),
              f"  20 made-up groups: noise mean {np.mean([v[0] for v in c['groups']['noise']]):+.4f}, {sum(word(v) == 'less bias' for v in c['groups']['noise'])} meet the rule; signal mean {np.mean([v[0] for v in c['groups']['signal']]):+.4f}, {sum(word(v) == 'less bias' for v in c['groups']['signal'])} meet it",
              f"  made-up: {c['madeup']}", f"  again: {again}"]
    if not all(ok.values()):
        lines.append("A CHECK FAILS: NO COMPARISON IS READ")
    else:
        d = json.loads(Path(a.result).read_text())
        at = lambda ask, s, y="bias", g=X.COUNTS, where="answers": d[where][f"{ask}; {s}; {y}; {g}"]
        lines.append("\nMAIN: bias left by big + second copy minus bias left by big + small (above 0: small regions leave less)")
        for s in X.SCANS:
            lines += [f"  {s}: {f(at(MAIN, s))}: {word(at(MAIN, s)).upper()}", f"     plain mean {f(at(MAIN, s, g='253, plain mean'))}; mean of the runs {f(at(MAIN, s, where='mean of runs'))}; each base {', '.join(f'{x:+.4f}' for x in at(MAIN, s, where='each run'))}"]
        lines.append("\nREPORTED ONLY. Gains, above 0: the second code is better. bias (gentler); usual adjustment; reading")
        for ask in PAIRS:
            for s in X.SCANS:
                lines.append(f"  {ask}, {s}")
                lines += [f"     {g:36s} {f(at(ask, s, g=g))}; {f(at(ask, s, 'usual', g))}; {f(at(ask, s, 'reading', g))}" for g in SETS]
        for y in WHAT:
            lines.append(f"\n{y.upper()} of each code: " + "; ".join(SETS))
            if y != "reading":
                lines.append(f"  {'nothing adjusted':16s} " + " ".join(f"{x:.3f}" for x in d["nothing adjusted"].values()))
            lines += [f"  {k:4s} {s:11s} " + " ".join(f"{d['codes'][f'{k}; {s}; {y}; {g}']['value'][0]:.3f}" for g in SETS) for k in ARMS for s in X.SCANS]
        lines.append(f"\nBIAS RULE, usual adjustment: mean absolute error, all 253; the other 169 (limit {RULE})")
        lines += [f"  {k:16s} {v['all 253']:.4f}; {v['the other 169']:.4f}  {'HOLDS' if v['all 253'] <= RULE else 'DOES NOT HOLD'}" for k, v in d["rule"].items()]
        lines += [f"  gain of the main comparison foretold from reading, {s}: {v:+.4f}; found, usual adjustment: {at(MAIN, s, 'usual')[0]:+.4f}" for s, v in d["predicted"].items()]
        lines += ["", *(f"{k} = {v}" for k, v in NAMES.items())]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="", flush=True)
    return all(ok.values())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("which", choices=("first", "rest"))
    sub.add_parser("files").add_argument("--adni", required=True)
    m = sub.add_parser("madeup")
    m.add_argument("out")
    m.add_argument("--second", required=True)
    m.add_argument("--run", required=True)
    for flag in B.FLAGS:
        m.add_argument(flag)  # the job gives every part the same flags
    j = sub.add_parser("madejoin")
    j.add_argument("out")
    j.add_argument("--dir", required=True)
    r = sub.add_parser("score")
    r.add_argument("out")
    for flag in ("--kind", "--how", "--chunk", *B.FLAGS):
        r.add_argument(flag, required=True)
    for cmd, flags in (("checks", ("--parts", "--adni", "--madeup")), ("join", ("--parts", "--checks")), ("rule", ("--checks", "--again"))):
        q = sub.add_parser(cmd)
        q.add_argument("result" if cmd == "rule" else "out")
        for flag in flags:
            q.add_argument(flag, required=True)
        if cmd == "rule":
            q.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "list":
        print("\n".join(" ".join(map(str, x)) for x in (FIRST if a.which == "first" else REST)))
        return 0
    good = {"files": files_cmd, "madeup": madeup_cmd, "madejoin": madejoin_cmd, "score": score_cmd, "checks": checks_cmd, "join": join_cmd, "rule": rule_cmd}[a.cmd](a)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
