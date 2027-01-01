"""Which saved codes belong to which set of stage 374 (labels are the saved ones; nothing is scored here). spec(name) -> dict(bank, x=[(run, path)], y=[...], lost={source scan: {run: [factors]}}, names)."""
import json
from pathlib import Path
import patch374 as P
C, ROOT = P.CAUSAL, P.ROOT
MAIN = ROOT / "bank_causal_nofield_fixedpos"
SPOT = Path("/data/natalia/synthetic_banks/stage374/c2_s283l")
SULC = Path("/data/natalia/synthetic_banks/stage374/c3_s295a63")
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
SOURCES, KEYS, TARGET = ("T1", "FLAIR"), {"T1": "emb_view1", "FLAIR": "emb_view2"}, {"T1": "flair", "FLAIR": "t1_04"}
BAR = 0.40


def spec(name):
    if name == "A":
        f = lambda kind, s: C / (f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100_s{s}.npz" if kind == "c10" else f"ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{s}.npz")
        lab, S = json.loads((C / "stage162/labels.json").read_text())["codes"], range(66, 76)
        assert all(lab[f"c10_s{s}"]["complete"] and not lab[f"ae10_s{s}"]["complete"] for s in S)
        lost = {v: {f"ae10_s{s}": [g for w, g in lab[f"ae10_s{s}"]["silent"] if w == v] for s in S} for v in SOURCES}
        return dict(bank=MAIN, names=NAMES, x=[(f"c10_s{s}", f("c10", s)) for s in S], y=[(f"ae10_s{s}", f("ae10", s)) for s in S], lost=lost)
    if name == "C1":
        f = lambda s: (f"s{s}", C / f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c8_20k_s{s}.npz")
        bad = [int(r.split()[0][4:]) for r in (C / "stage284/a20.txt").read_text().splitlines() if r.startswith("e8_s") and r.rstrip().endswith("fails")]
        assert sorted(bad) == [9, 11, 16, 17]
        return dict(bank=MAIN, names=NAMES, x=[f(s) for s in range(6, 26) if s not in bad], y=[f(s) for s in sorted(bad)], lost={v: {f"s{s}": ["burden"] for s in bad} for v in SOURCES})
    folder, key, factor, bank, path = {"C2": ("stage296", "w11", "spot", SPOT, "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s283l_codebatch_predict0_c11_20k_s%d.npz"),
                                       "C3": ("stage295", "a63_c10", "sulcal", SULC, "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295a63_abl_codebatch_predict1_c10_20k_a100_s%d.npz")}[name]
    rows = json.loads((C / folder / "run/scores.json").read_text())["rows"]
    names, x, y = rows[f"{key}_s6"]["names"], [], []
    for s in range(6, 16):
        r = rows[f"{key}_s{s}"]; have = min(r[v]["r2"][names.index(factor)] for v in SOURCES) >= BAR  # held = read in both scans, as stages 295 and 296 count
        (x if have else y).append((f"s{s}", (C / "stage296/bundles" if name == "C2" else C) / (path % s)))
    return dict(bank=bank, names=names, x=x, y=y, lost={v: {r: [factor] for r, _ in y} for v in SOURCES})


if __name__ == "__main__":
    for n in ("A", "C1", "C2", "C3"):
        s = spec(n); print(n, "holds", [r for r, _ in s["x"]], "lost", s["lost"], "all files there:", all(Path(p).exists() for _, p in s["x"] + s["y"]))
