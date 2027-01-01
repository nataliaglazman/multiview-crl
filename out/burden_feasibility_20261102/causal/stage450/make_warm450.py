"""Makes stage 450's trainer copy (warm.py here) from stage 404's (0b6b681387e7): one new option, --match-head OUT, off by default, and --projector allowed with --backbone ae when it is on. Every change is an
exact replacement that must match once. Rules in causal/stage450/RULES.md.   python make_warm450.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage404" / "warm.py", "0b6b681387e7"
DOC = '''  --tau         (the option above) is allowed with --backbone ae. Left out, or at 0.1, it trains exactly as stage 353's does.
'''
CLASS = '''def projector_linearity(projector, codes, device):
'''
OPTION = '''    p.add_argument("--batch-size", type=int, default=None, help="People a step in place of the recipe's (stage 404; off)")
'''
REFUSED = '''        or a.remainder_units or a.critic_weights or a.entropy_units or a.projector or a.imix or a.linear_head
        or a.harmonic_weight or a.tau_cycle is not None'''
VALID = '''    if a.imix and (
        a.pool == "gap"
'''
BUILD = '''            projector = Projector(units, a.projector).to(a.device)
        print(f"projector head {units} -> {a.projector} -> {units}, shared by both views, identity at the start", flush=True)
'''
SAVED = '''state["projector"] = {"head": projector.state_dict(), "hidden": a.projector}
'''
EDITS = [
    (DOC, DOC + '''
Stage 450's copy of stage 404's (0b6b681387e7; rules in causal/stage450/RULES.md), with one change, off by default:
  --match-head OUT  with --projector H: the head is an ordinary throwaway one, a layer of H units (GELU) and a layer down to OUT numbers,
                randomly started, with no shortcut past it, behind --projector's own per-view scale; allowed with --backbone ae.
                The matching loss reads the OUT numbers only. Evaluations, look-alike batches and exports read the code before it.
'''),
    (CLASS, '''class MatchHead(Projector):
    """Stage 450: --projector's per-view scale, then units -> hidden (GELU) -> out, randomly started, without the identity path."""

    def __init__(self, units, hidden, out):
        super().__init__(units, hidden)
        del self.linear
        self.mlp = nn.Sequential(nn.Linear(units, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, pair):
        return self.mlp(self.gauged(pair))


''' + CLASS),
    (OPTION, OPTION + '''    p.add_argument("--match-head", type=int, default=None, help="Numbers the throwaway head of --projector hidden units ends in (stage 450; off)")
'''),
    (REFUSED, REFUSED.replace("a.projector or", "(a.projector and a.match_head is None) or")),
    (VALID, '''    if a.match_head is not None and (a.projector is None or a.match_head < 2 or a.recon_only or a.vicreg or a.tau is not None):  # stage 450
        raise ValueError("--match-head needs --projector and at least 2 numbers, without --recon-only, --vicreg or --tau")
''' + VALID),
    (BUILD, '''            projector = (Projector(units, a.projector) if a.match_head is None else MatchHead(units, a.projector, a.match_head)).to(a.device)
        if a.match_head is None:
            print(f"projector head {units} -> {a.projector} -> {units}, shared by both views, identity at the start", flush=True)
        else:
            print(f"throwaway matching head {units} -> {a.projector} -> {a.match_head}, shared by both views, random start (stage 450)", flush=True)
'''),
]


def main():
    text = SOURCE.read_text()
    if hashlib.sha256(text.encode()).hexdigest()[:12] != SOURCE_SHA:
        raise SystemExit(f"{SOURCE} is not {SOURCE_SHA}")
    for k, (old, new) in enumerate(EDITS, 1):
        if text.count(old) != 1:
            raise SystemExit(f"edit {k} matches {text.count(old)} times")
        text = text.replace(old, new)
    (HERE / "warm.py").write_text(text)
    print("wrote warm.py", hashlib.sha256(text.encode()).hexdigest()[:12], len(EDITS), "edits")


if __name__ == "__main__":
    main()
