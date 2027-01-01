"""Makes stage 382's trainer copy (warm.py here) from stage 301's (74919e5963e4): one new option, --cube-swap, off by default. Every change is an exact replacement that must match once.
   python make_warm382.py"""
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
STREAM = '''    predict_subjects, predict_aug = None, None
    if a.predict_batches'''
RESUME = '''        "predict_aug": predict_aug,
    }
'''
LOOP = '''        x = train.images(indices, a.device)
        whole_t1 = x[: len(indices)]
'''
EDITS = [
    (DOC, DOC + '''
Stage 382's copy of stage 301's (74919e5963e4; rules in causal/stage382/NOTES.md), with one option, off by default:
  --cube-swap  before the jitter, rows 17 to 32 of each batch become 4 groups of 4 people who differ only inside one small
               cube (cubes382.py), from their own random stream (seed + 6). Without it, it trains exactly as stage 301's
               does (check_copy382.py).
'''),
    (OPTION, '''    p.add_argument("--cube-swap", action="store_true", help="Half of each batch differs only inside one small cube (stage 382; off)")
''' + OPTION),
    (READ, '''    args = run_args()
    if a.cube_swap and (a.queue or a.remainder_units or a.predict_batches == "uniform" or a.harmonic_weight or a.recon_weight
                        or a.recon_only or a.supervise or a.half_views or a.residual or a.seed is None):
        raise ValueError("--cube-swap needs --seed and the plain contrastive term alone on whole scans (stage 382)")
    if a.remainder_units is not None:
        a.remainder_neighbours ='''),
    (STREAM, '''    cube_rng, places = None, None
    if a.cube_swap:  # stage 382
        import cubes382

        cube_rng = np.random.default_rng(args.seed + 6)
        places = cubes382.corners(cubes382.brain_counts(train, a.device), len(train))
        print("cube swap: rows 17 to 32 are 4 groups of 4 people, own random stream (stage 382); allowed places by side "
              + ", ".join(f"{side}: {len(c)}" for side, c in places.items()), flush=True)
''' + STREAM),
    (RESUME, '''        "predict_aug": predict_aug,
        "cube": cube_rng,
    }
'''),
    (LOOP, '''        x = train.images(indices, a.device)
        if a.cube_swap:  # stage 382
            x, _ = cubes382.swapped(x, indices, train, places, cube_rng, a.device)
        whole_t1 = x[: len(indices)]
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
