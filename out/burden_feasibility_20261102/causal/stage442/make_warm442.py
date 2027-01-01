"""Makes stage 442's trainer copy (warm.py here) from stage 404's (0b6b681387e7). New options, all off by default. Every change is an exact replacement that must match once.   python make_warm442.py"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage404" / "warm.py", "0b6b681387e7"
DOC = '''  --tau         (the option above) is allowed with --backbone ae. Left out, or at 0.1, it trains exactly as stage 353's does.
'''
OPTION = '''    p.add_argument("--batch-size", type=int, default=None, help="People a step in place of the recipe's (stage 404; off)")
'''
CHECK = '''    args = run_args()
    if a.lr is not None:  # stage 353
'''
REBUILD = '''            rebuild(cb.nearest_neighbours(np.concatenate(codes, 1), size), args.loader_seed + step)
'''
TRAIN = '''    train = Bank(a.bank, "train", a.t1key, residual=a.residual, real=a.real)
'''
MOVE = '''        clean = x
        if a.jitter or a.rotate:
'''
WEIGHT = '''                loss = recon_w * terms_recon
'''
STREAMS = '''        "predict_aug": predict_aug,
    }
    resume_streams ='''
AUG = '''    mixer = np.random.default_rng(None if args.seed is None else args.seed + 5)  # --imix's lam and partners only
'''
HELPERS = '''SAME_SHARE = 0.7  # stage 442


def scanner_table(path, split, people):
    """Stage 442: each person's scanner group (0, 1, ...) in the order of the bank's rows, and the groups' names."""
    with np.load(path) as f:
        group, names = np.asarray(f[split]), [str(n) for n in f["names"]]
    if group.shape != (people,) or not np.issubdtype(group.dtype, np.integer) or group.min() < 0 or group.max() >= len(names):
        raise ValueError(f"{path}: not one group for each of the {people} people of {split}")
    return group, names


def group_neighbours(features, group, count):
    """Stage 442: cb.nearest_neighbours, with the same scale for everybody, but only among people of the same scanner group."""
    from sklearn.neighbors import NearestNeighbors

    features = cb.standardize(np.asarray(features, dtype=np.float64))
    out = np.empty((len(features), count), dtype=np.int64)
    for g in np.unique(group):
        rows = np.flatnonzero(group == g)
        if len(rows) <= count:
            raise ValueError(f"scanner group {g} has {len(rows)} people, too few for {count} neighbours")
        near = NearestNeighbors(n_neighbors=count + 1).fit(features[rows]).kneighbors(features[rows], return_distance=False)
        out[rows] = np.stack([rows[r[r != i][:count]] for i, r in enumerate(near)])
    return out


'''
BANKCLASS = '''class Bank:
    def __init__(self, root, split, t1key, n=None, residual=False, real=False):
'''
RNG = '''    rng = np.random.default_rng(args.seed)
    aug = np.random.default_rng(None if args.seed is None else args.seed + 1)
'''
FIRST = '''    if resumed is None:
        record(0, {})
'''
EDITS = [
    (DOC, DOC + '''
Stage 442's copy of stage 404's (0b6b681387e7), with these options, all off by default; left out, it trains exactly as stage 404's (check442.py):
  --continue-from FILE  start from a saved network of the same kind: its encoders and running statistics and, with --recon-only, its decoders and
                its rebuilding weight. The file holds no optimiser, so the optimiser starts fresh at the learning rate (as the recipe always does: it
                has no warm-up). The draws of people, shifts and disturbances are new ones, not those of the network's first training.
  --scanner-batches TABLE  with --code-batches: every batch comes from one scanner group. An anchor person is drawn as before (so a group comes up
                as often as it has people), and the look-alikes are the nearest people within the anchor's group.
  --move        made-up head movement (move442.py), drawn for every scan by itself, before the shifts and turns.
  --look strong the scanner's look, stage 266's four kinds at its strong setting (disturb442.py), drawn for every scan by itself, after --move.
                With --recon-only the scan to rebuild is the one before the disturbances (and the shifts).
  --same-code W with --recon-only and a disturbance: W x (mean squared difference of the codes of two separately disturbed versions) / (variance of
                the codes in the batch), averaged over T1 and FLAIR as the rebuilding loss is, added to the loss. auto: W = SAME_SHARE x the saved
                network's rebuilding loss on undisturbed training people, summed over T1 and FLAIR.
'''),
    (OPTION, OPTION + '''    p.add_argument("--continue-from", default=None, help="Saved network to train on from (stage 442; off)")
    p.add_argument("--scanner-batches", default=None, help="Table of scanner groups: one group a batch (stage 442; off)")
    p.add_argument("--move", action="store_true", help="Made-up head movement on the device (stage 442; off)")
    p.add_argument("--look", choices=("strong",), default=None, help="Changed look on the device (stage 442; off)")
    p.add_argument("--same-code", default="0", help="Weight of the two-versions penalty on the code, or auto (stage 442; off)")
'''),
    (CHECK, '''    if a.scanner_batches and not a.code_batches:  # stage 442
        raise ValueError("--scanner-batches needs --code-batches")
    same_weight = None if a.same_code == "auto" else float(a.same_code)
    if (same_weight is not None and not (np.isfinite(same_weight) and same_weight >= 0)) or (same_weight != 0 and not (a.recon_only and (a.move or a.look))):
        raise ValueError("--same-code must be nonnegative or auto, and needs --recon-only and --move or --look")
    if same_weight is None and not a.continue_from:
        raise ValueError("--same-code auto needs --continue-from")
    if a.continue_from and (a.backbone != "ae" or a.init != "cold" or a.seed is None):
        raise ValueError("--continue-from needs --backbone ae, init cold and --seed")
    if (a.move or a.look or a.continue_from) and (
        a.residual or a.queue or a.half_views is not None or a.remainder_units or a.predict_weight or a.harmonic_weight or a.imix or a.projector
    ):
        raise ValueError("--move, --look and --continue-from are for the plain scan-only networks")
''' + CHECK),
    (BANKCLASS, HELPERS + BANKCLASS),
    (TRAIN, TRAIN + '''    scanner_group = None  # stage 442
    if a.scanner_batches:
        scanner_group, scanner_names = scanner_table(a.scanner_batches, "train", len(train))
        print("one scanner group a batch:", ", ".join(f"{n} {c}" for n, c in zip(scanner_names, np.bincount(scanner_group, minlength=len(scanner_names)))), flush=True)
    disturber, disturb_rng = None, None
'''),
    (RNG, '''    if a.continue_from:  # stage 442: draws that the network's first training did not have
        args.seed, args.loader_seed = args.seed + 10**6, args.loader_seed + 10**6
''' + RNG + '''    if a.move or a.look:  # stage 442
        import disturb442

        disturb_rng = np.random.default_rng(None if args.seed is None else args.seed + 6)
        disturber = disturb442.Disturber(disturb_rng, a.steps, a.move, disturb442.STRONG if a.look else None)
        print(disturber.line(), flush=True)
'''),
    (REBUILD, '''            if scanner_group is None:
                rebuild(cb.nearest_neighbours(np.concatenate(codes, 1), size), args.loader_seed + step)
            else:  # stage 442
                rebuild(group_neighbours(np.concatenate(codes, 1), scanner_group, size), args.loader_seed + step)
'''),
    (STREAMS, STREAMS.replace("    }\n", '''        "disturb": disturb_rng,
    }
''')),
    (FIRST, '''    if a.continue_from:  # stage 442
        saved = torch.load(a.continue_from, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        pool.load_state_dict(saved["pool"])
        if (recon is not None) != ("recon" in saved):
            raise ValueError("--continue-from: a network of the other kind")
        if recon is not None:
            recon.load_state_dict(saved["recon"]["decoders"])
            recon_w = saved["recon"]["weight"]
        print("continued from a saved network of step", saved["step"], "with a fresh optimiser at learning rate", args.lr, "| rebuilding weight", recon_w, flush=True)
        del saved
        if same_weight is None:  # the share of the loss that the penalty has is then alike whatever the scale of the rebuilding loss
            start_loss = 2 * heldout_recon(model, pool, recon, Bank(a.bank, "train", a.t1key, 320, a.residual, a.real), units, a.device)
            same_weight = SAME_SHARE * start_loss
            print(f"two-versions penalty: weight {same_weight:.5f}, {SAME_SHARE:g} x the saved network's rebuilding loss on 320 undisturbed training people, T1 and FLAIR added ({start_loss:.5f})", flush=True)
''' + FIRST),
    (MOVE, '''        clean = x
        if disturber is not None:  # stage 442
            x = disturber(x, step)
        if a.jitter or a.rotate:
'''),
    (WEIGHT, WEIGHT + '''                if same_weight:  # stage 442
                    other = disturber(clean, step)
                    if a.jitter or a.rotate:
                        other = jitter(other, a.jitter, a.rotate, aug, a.shared_jitter)
                    second = pool(model._encode(other, 2, None))[:, :units]
                    same = sum(
                        (code[v * b : (v + 1) * b, :units] - second[v * b : (v + 1) * b]).square().mean()
                        / code[v * b : (v + 1) * b, :units].var(0, unbiased=False).mean().clamp_min(1e-12)
                        for v in range(2)
                    ) / 2
                    terms["same"] = same.detach()
                    loss = loss + same_weight * same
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
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    (HERE / "whole442.py").write_text((HERE.parent / "stage404" / "whole404.py").read_text().replace("404", "442").replace("0b6b681387e7", sha).replace("(--batch-size, --tau)", "(--continue-from, --scanner-batches, --move, --look, --same-code)"))
    print("wrote warm.py", sha, len(EDITS), "edits")


if __name__ == "__main__":
    main()
