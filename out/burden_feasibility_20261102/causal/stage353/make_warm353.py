"""Makes stage 353's trainer copy (warm.py here) from stage 301's (74919e5963e4): one new option, --lr, off by default. Every change is an exact
replacement that must match once. Rules in causal/stage353/NOTES.md.   python make_warm353.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage301" / "warm.py", "74919e5963e4"
DOC = '''"""The real self-supervised objective, end to end, with no labels in training (except the --supervise diagnostic).
'''
OPTION = '''    p.add_argument(
        "--weight-decay",
'''
READ = '''    args = run_args()
    if a.remainder_units is not None:
        a.remainder_neighbours ='''
EDITS = [
    (DOC, DOC + '''
Stage 353's copy of stage 301's (74919e5963e4; rules in causal/stage353/NOTES.md), with one option, off by default:
  --lr  the learning rate, in place of the recipe's 1e-4. At 1e-4 it trains exactly as stage 301's does (check_copy353.py).
'''),
    (OPTION, '''    p.add_argument("--lr", type=float, default=None, help="Learning rate in place of the recipe's (stage 353; off)")
''' + OPTION),
    (READ, '''    args = run_args()
    if a.lr is not None:  # stage 353
        if not (np.isfinite(a.lr) and a.lr > 0):
            raise ValueError("--lr must be finite and positive")
        args.lr = a.lr
        print("learning rate", args.lr, "(stage 353)", flush=True)
    if a.remainder_units is not None:
        a.remainder_neighbours ='''),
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
