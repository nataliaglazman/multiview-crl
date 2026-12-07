"""Stage 128's reading (rules in HANDOFF section 6, written 4 Dec about 15:30, before any result): the calibration
(W+P amplifies W's bias in task P by at least 1.10; the anchors remove at least .80 of P's confounding), then rule P,
the paired difference in differences of the share removed, chart against the 64³ autoencoder, between tasks P and G.
Then, described, every set in G and P: share, bias, spread over seeds and coverage, and the spread's rise from G to P.

    python summary.py SCORE_JSON
"""

import json
import sys
from pathlib import Path

VIEWS = ("T1", "FLAIR")
CHART, AUTOENCODER = "20/chart", "ae64/code"
AMPLIFY, ORACLE = 1.10, 0.80
ROWS = (("W", "W alone"), ("W+P", "W + protocol"), ("anchors", "the anchors"), ("anchors+P", "anchors + protocol"),
        ("20/code", "20-unit code"), ("20/twin", "its twin"), ("20/chart", "its 14-unit chart"),
        ("16/code", "16-unit code"), ("16/chart", "its 11-unit chart"), ("ae64/code", "64³ autoencoder"),
        ("ae64/twin", "untrained"), ("ae16/code", "16³ autoencoder"), ("ae16/twin", "untrained"),
        ("image", "image PCA (64)"))


def rule_p(deltas):
    if all(d >= 0.10 for d in deltas):
        return "the protocol path costs the reconstruction code"
    if all(abs(d) <= 0.05 for d in deltas):
        return "no cost"
    return "unresolved"


def cell(effects, task, key):
    return effects.get(task, {}).get(key)


def keys(key):
    return [key] if key in ("W", "W+P", "anchors", "anchors+P") else [f"{key}/{v}" for v in VIEWS]


def read(path):
    report = json.loads(Path(path).read_text())
    eff = report["effects"]["heldout"]["rbf"]
    p = report.get("protocol_task", {})
    lines = ["== Stage 128: the protocol path, the method's 14-unit chart against the 64³ autoencoder as adjustment sets",
             f"   held-out subjects ({report['subjects']['heldout']}), rbf learner; task P = G plus the {p.get('label')} "
             f"score in the propensity only; T1 / FLAIR",
             f"   protocol classes: {', '.join(p.get('classes', []))}; counts {p.get('counts')}"]
    result = {}
    amp = abs(eff["P"]["W+P"]["bias"]) / max(abs(eff["P"]["W"]["bias"]), 1e-12)
    oracle = eff["P"]["anchors"]["removed"]
    calibrated = amp >= AMPLIFY and oracle is not None and oracle >= ORACLE
    lines.append(f"\n-- Calibration: W+P's bias / W's in task P {amp:.2f} (needs {AMPLIFY:.2f}); the anchors remove "
                 f"{oracle:.2f} (needs {ORACLE:.2f}): {'holds' if calibrated else 'FAILS (a design failure)'}")
    result["calibrated"] = calibrated

    share = lambda task, key: eff[task][key]["removed"]  # noqa: E731
    deltas = []
    lines.append("\n-- Rule P: Δ = [share_P(chart) − share_P(autoencoder)] − [share_G(chart) − share_G(autoencoder)]")
    for v in VIEWS:
        c_p, a_p = share("P", f"{CHART}/{v}"), share("P", f"{AUTOENCODER}/{v}")
        c_g, a_g = share("G", f"{CHART}/{v}"), share("G", f"{AUTOENCODER}/{v}")
        deltas.append((c_p - a_p) - (c_g - a_g))
        lines.append(f"  {v:6s} P: chart {c_p:+.2f}, autoencoder {a_p:+.2f}; G: chart {c_g:+.2f}, autoencoder "
                     f"{a_g:+.2f}; Δ {deltas[-1]:+.2f}")
    result["P"] = rule_p(deltas) if calibrated else "unreadable: the calibration fails"
    result["deltas"] = deltas
    lines.append(f"rule P: {result['P']}")

    for subset, learner in (("heldout", "rbf"), ("heldout", "linear"), ("all", "rbf")):
        e = report["effects"].get(subset, {}).get(learner)
        if not e:
            continue
        lines.append(f"\n-- Described: {subset} subjects, {learner} learner; share removed (bias, spread over seeds, "
                     "coverage) in G and P, and the spread's ratio P / G")
        for key, name in ROWS:
            parts = []
            for k in keys(key):
                g, q = cell(e, "G", k), cell(e, "P", k)
                if g is None or q is None:
                    continue
                share_g = "  –  " if g["removed"] is None else f"{g['removed']:+.2f}"
                share_q = "  –  " if q["removed"] is None else f"{q['removed']:+.2f}"
                ratio = q["sd"] / g["sd"] if g["sd"] > 0 else float("nan")
                parts.append(f"G {share_g} ({g['bias']:+.3f}, {g['sd']:.3f}, {g['coverage']:.2f}) "
                             f"P {share_q} ({q['bias']:+.3f}, {q['sd']:.3f}, {q['coverage']:.2f}) ×{ratio:.2f}")
            if parts:
                lines.append(f"  {name:20s} " + "  |  ".join(parts))
    return result, "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(read(sys.argv[1])[1], end="")
