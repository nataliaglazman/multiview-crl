"""Makes stage 404's trainer copy (warm.py here) from stage 353's (87efbcb4e239): one new option, --batch-size, and the trainer's own --tau allowed with --backbone ae. Both off by default. Every change
is an exact replacement that must match once. Rules in causal/stage404/RULES.md.   python make_warm404.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage353" / "warm.py", "87efbcb4e239"
DOC = '''  --lr  the learning rate, in place of the recipe's 1e-4. At 1e-4 it trains exactly as stage 301's does (check_copy353.py).
'''
OPTION = '''    p.add_argument("--lr", type=float, default=None, help="Learning rate in place of the recipe's (stage 353; off)")
'''
REFUSED = '''        or a.harmonic_weight or a.tau is not None or a.tau_cycle is not None or a.backbone_scale is not None
'''
READ = '''        print("learning rate", args.lr, "(stage 353)", flush=True)
'''
EDITS = [
    (DOC, DOC + '''
Stage 404's copy of stage 353's (87efbcb4e239; rules in causal/stage404/RULES.md), with two changes, off by default:
  --batch-size  the number of people a step, in place of the recipe's 32. Left out, or at 32, it trains exactly as stage 353's does
                (check_copy404.py). The held-out loss and "top-1@" are then taken at that size too.
  --tau         (the option above) is allowed with --backbone ae. Left out, or at 0.1, it trains exactly as stage 353's does.
'''),
    (OPTION, OPTION + '''    p.add_argument("--batch-size", type=int, default=None, help="People a step in place of the recipe's (stage 404; off)")
'''),
    (REFUSED, '''        or a.harmonic_weight or a.tau_cycle is not None or a.backbone_scale is not None  # stage 404: --tau allowed
'''),
    (READ, READ + '''    if a.batch_size is not None:  # stage 404
        if a.batch_size < 2:
            raise ValueError("--batch-size must be at least 2")
        args.batch_size = a.batch_size
        print("batch size", args.batch_size, "(stage 404)", flush=True)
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
