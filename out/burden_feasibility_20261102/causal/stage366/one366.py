"""Stage 366's bias scorer (rules: causal/stage366/NOTES.md, written before any joined number): region codes and whole-brain codes side by side through
stage 350's bias test (one339.bias_cmd, ways323.estimate), whose code is used unchanged. Nothing is trained. Group results only: no subject ID, no per-person value.

  python one366.py list                                                       # the parts: CODE HOW CHUNK
  python one366.py bias OUT.npz --kind K --how H --chunk I/N --w16 FILE <input flags>
  python one366.py join OUT.json --parts DIR --adni DIR --measures F          # a failed gate: only the gate is written
  python one366.py rule OUT.json [--out TXT]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import codes323 as Q
import one339 as O
import one350 as N
import pairs328 as P
import score305 as S
import ways323 as M
from check318 import ends, middle

CHUNKS, HOWS = 6, ("T1", "FLAIR", "side")
SAVED = ("E", "R", "W16")  # stage 350's own codes, scored again
NAMES = {"E": "R   regions", "R": "W   one whole-brain network", "W16": "S   sixteen whole-brain networks", "EW": "RW  regions + one whole-brain network", "EE": "RR  two region copies",
         "ES": "RS  regions + sixteen whole-brain networks", "EX": "RX  regions + whole-brain network of other people"}
SHORT = {k: v.split()[0] for k, v in NAMES.items()}
PARTS = [(k, h, f"{i}/{CHUNKS}") for k in NAMES for h in HOWS for i in range(CHUNKS)]
SCANS = {"one scan": "one", "both scans": "side"}
PAIRS = (("E", "EW"), ("EE", "EW"), ("E", "EE"), ("E", "ES"), ("EW", "ES"), ("EE", "ES"), ("E", "EX"), ("EX", "EW"), ("R", "EW"), ("R", "E"), ("W16", "E"), ("R", "W16"))  # the first minus the second
WAYS = (M.GENTLE, "as now")
KEYS = ("price", "unread", "bias", "spread")
LESS, NONE = "real difference: less bias", "no difference that counts"


def beside(x, y, order=None):
    """Two codes of the same people, column by column side by side. order: (training, new) rows of the second code, to give it to other people."""
    new = [np.asarray(y[i]) if order is None else np.asarray(y[i])[:, order[i - 3]] for i in (3, 4)]
    return ("code", x[1] + y[1], None, *(np.concatenate([np.asarray(x[i]), v], axis=2) for i, v in zip((3, 4), new)))


def load(adni, kind, w16):
    """{label: representation} of one arm, and the people's IDs. The columns of the codes themselves are not touched."""
    import adni_anchors as A

    def of(k):
        reps, ids = A.representations(N.files(adni, k, w16), {}, [], None)
        assert all(r[1] == 512 for r in reps.values()), "another width"
        return reps, ids

    e, ids = of("E")
    if kind == "E":
        return e, ids
    second = {"EE": "E", "EW": "R", "EX": "R", "ES": "W16"}.get(kind, kind)
    y, theirs = of(second)
    assert all(np.array_equal(p, q) for p, q in zip(ids, theirs)), "other people, or another order"
    if kind in SAVED:
        return y, ids
    at = lambda s: e[f"E_s{s}"]
    if kind == "EE":
        a, b, c = S.SEEDS
        out = {f"EE_s{p}_s{q}": beside(at(p), at(q)) for p, q in ((a, b), (a, c), (b, c))}
    elif kind == "ES":
        out = {f"ES_s{s}": beside(at(s), y["W16_s0"]) for s in S.SEEDS}
    else:
        r = np.random.default_rng(366)
        order = [r.permutation(len(x)) for x in ids] if kind == "EX" else None
        out = {f"{kind}_s{s}": beside(at(s), y[f"R_s{s}"], order) for s in S.SEEDS}
    assert len(out) == 3 and all(r[1] == 1024 == r[3].shape[2] == r[4].shape[2] for r in out.values())
    return out, ids


def part(a):
    O.load = lambda adni, kind: load(adni, kind, a.w16)
    O.bias_cmd(a)


def join(a):
    parts, order = Path(a.parts), F.measures_of(a.measures)
    out = {"measures": len(order), "gate": {}}
    for k, h, c in PARTS:
        if k in SAVED:
            name = f"{O.name_of('bias', k, h, c)}.npz"
            out["gate"][f"{k} {h}"] = max(O.distance(parts / name, Path(a.adni) / "stage350/parts" / name, KEYS), out["gate"].get(f"{k} {h}", 0.0))
    got = {(k, h): Q.load_parts(parts, f"bias_{k}_{h}") for k in NAMES for h in HOWS}
    assert all(set(v) == set(order) for v in got.values()), "a part is missing"
    stack = lambda v, key: np.stack([v[x][key] for x in order], -1)
    price = stack(got["E", "T1"], "price")
    out["gate"]["nothing adjusted"] = max(O.far(stack(v, "price"), price) for v in got.values())
    if all(v <= O.SAME for v in out["gate"].values()):
        bias, unread = (P.with_one({k: stack(v, key) for k, v in got.items()}) for key in ("bias", "unread"))
        groups = {"84 measures": list(range(len(order))), "lesion load": [order.index(B.LESION)]}
        out["nothing adjusted"] = ends(price.mean(-1))
        out["arms"], out["pairs"] = {}, {}
        for s, h in SCANS.items():
            for way in WAYS:
                i = M.WAYS.index(way)
                for g, v in groups.items():
                    mean = {k: bias[k, h][:, i][..., v].mean(-1) for k in NAMES}
                    for k, x in mean.items():
                        out["arms"][f"{k}; {s}; {g}; {way}"] = {"bias": ends(middle(x)), "runs": x[:, 0].tolist()}
                    for r, k in PAIRS:
                        out["pairs"][f"{r}; {k}; {s}; {g}; {way}"] = O.compare(mean[r], mean[k])
                for r, k in PAIRS:
                    out["pairs"][f"{r}; {k}; {s}; 84 measures; {way}"]["lower in"] = int((middle(bias[k, h][:, i])[0] < middle(bias[r, h][:, i])[0]).sum())
        out["read"] = {f"{k}; {s}": ends(middle(1 - unread[k, h].mean(-1))) for k in NAMES for s, h in SCANS.items()}
    Path(a.out).write_text(json.dumps(out, default=float))
    print("JOINED", out["gate"], flush=True)


def verdict(d):
    """The three sentences of the rules, from the gentler adjustment over the 84 measures."""
    at = lambda r, k: [d["pairs"][f"{r}; {k}; {s}; 84 measures; {M.GENTLE}"] for s in SCANS]
    words = [O.word(v) for v in at("E", "EW")]
    if words == [LESS, LESS]:
        first = "JOINED LEAVES LESS BIAS"
    elif words == [NONE, NONE]:
        first = "NO GAIN WORTH HAVING"
    else:
        first = "; ".join(f"{s}: {w}" for s, w in zip(SCANS, words)).upper() + (" (UNCLEAR: ONE OF TWO)" if LESS in words else " (NO CLEAR GAIN)")
    reason = all(v["delta"][1] > 0 for v in at("EE", "EW"))
    size = [O.word(v) for v in at("EE", "EW")]
    second = "THE WHOLE-BRAIN CODE IS THE REASON, NOT THE SIZE" if reason else "SIZE COULD EXPLAIN IT"
    if words != [LESS, LESS]:
        second = f"(no joined gain to explain) RW below RR in both settings: {'yes' if reason else 'no'}"
    return first, second, "; ".join(f"{s}: {w}" for s, w in zip(SCANS, size))


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    s, f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]", lambda x: f"{x[0]:.4f} [{x[1]:.4f}, {x[2]:.4f}]"
    ok = all(v <= O.SAME for v in d["gate"].values())
    lines = [f"GATE, stage 350's R, W and S again: largest distance {max(d['gate'].values()):.1e} (allowed {O.SAME:.0e}): {'passes' if ok else 'FAILS'}"]
    if not ok:
        lines.append("THE GATE FAILS: NOTHING IS READ")
    else:
        first, second, size = verdict(d)
        lines += [f"nothing adjusted: {f(d['nothing adjusted'])}", "", f"VERDICT 1 (R minus RW): {first}", f"VERDICT 2 (RR minus RW): {second}; words: {size}"]
        for way in WAYS:
            lines.append(f"\nBIAS LEFT, {d['measures']} measures, {'gentler (decides)' if way == M.GENTLE else 'usual adjustment (beside)'}; runs in brackets")
            for k in NAMES:
                for scans in SCANS:
                    v = d["arms"][f"{k}; {scans}; 84 measures; {way}"]
                    lines.append(f"  {NAMES[k]}, {scans}: {f(v['bias'])} ({', '.join(f'{x:.4f}' for x in v['runs'])})")
            lines.append("  Differences, above 0: the second leaves less bias")
            for r, k in PAIRS:
                for scans in SCANS:
                    v = d["pairs"][f"{r}; {k}; {scans}; 84 measures; {way}"]
                    lines.append(f"  {SHORT[r]} minus {SHORT[k]}, {scans}: {s(v['delta'])}, pairs {min(v['pairs']):+.4f} to {max(v['pairs']):+.4f}, lower in {v['lower in']}: {O.word(v)}")
        lines.append("\nR2 of the 84 measures")
        lines += [f"  {SHORT[k]}, {scans}: {f(d['read'][f'{k}; {scans}'])}" for k in NAMES for scans in SCANS]
        lines.append("\nLesion load alone, no word")
        lines += [f"  {SHORT[r]} minus {SHORT[k]}, {scans}, {way}: {s(d['pairs'][f'{r}; {k}; {scans}; lesion load; {way}']['delta'])}" for r, k in PAIRS[:5] for scans in SCANS for way in WAYS]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)
    return int(not ok)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("bias")
    r.add_argument("out")
    for flag in ("--kind", "--how", "--chunk", "--measures", "--w16", *B.FLAGS):
        r.add_argument(flag, required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    for flag in ("--parts", "--measures", "--adni"):
        j.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "list":
        print("\n".join(" ".join(x) for x in PARTS))
        return 0
    if a.cmd == "rule":
        return rule(a.result, a.out)
    {"bias": part, "join": join}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
