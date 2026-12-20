"""Makes stage 276's trainer copy (warm.py here) from stage 267's (cee2a4d38d02), every change an exact replacement that
must match once. Rules in causal/stage276/NOTES.md.

  python causal/stage276/make_warm276.py
"""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage267" / "warm.py"
SOURCE_SHA = "cee2a4d38d02"

EDITS = [
    # 1. The docstring.
    (
        """                codes with the residual set to zero). Needs no --residual.
""",
        """                codes with the residual set to zero). Needs no --residual.

Stage 276's copy of stage 267's (cee2a4d38d02; rules in causal/stage276/NOTES.md), with four options, all off by
default; with them off it trains exactly as stage 267's copy does (check_copy276.py compares them). Two changes change
no number: the scans of a batch are read row by row in eight threads in the bank's dtype and made float32 on the device
(the same tensors as before), and the time per step in the log counts from the first step this process trained.

  --fifth-conv  with --backbone ae: E512's fourth convolution repeated after it (64 -> 64 channels, kernel 4, stride 2,
                GELU), so the map is (edge / 32)^3 cells (6^3 at 1 mm, edge 192) and the linear map E512's size.
  --extra-bank DIR  stage 246's option: an extra bank's training rows join the bank's training split, in stage 246's
                fixed shuffled order (seed 246); the log's training readouts use the joined rows. With --cut-residual
                the extra bank needs only its scans. The log and report name its rows and the digest of what is read.
  --extra-keep FILE  a .npy of the extra bank's row numbers (ascending, unique) to keep; its length and digest are
                logged (stage 276: near-duplicates dropped).
  --resume      each checkpoint also writes resume.pt (network, pool, optimiser, step, the random generators and the
                log's history). Started on a run folder that holds one, the run continues after that step instead of
                refusing the folder. With --backbone ae only; the step must be a multiple of --code-batches.
""",
    ),
    # 2. The fifth convolution.
    (
        """    def __init__(self, channels, edge, units):
        super().__init__()
        if edge % 16:
            raise ValueError(f"--backbone ae needs an edge divisible by 16, got {edge}")
        cells = edge // 16
        self.net = nn.Sequential(
            nn.Conv3d(channels, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * cells**3, units),
        )
""",
        """    def __init__(self, channels, edge, units, five=False):
        super().__init__()
        depth = 32 if five else 16
        if edge % depth:
            raise ValueError(f"--backbone ae needs an edge divisible by {depth}, got {edge}")
        cells = edge // depth
        layers = [
            nn.Conv3d(channels, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
        ]
        if five:  # stage 276 --fifth-conv: E512's fourth convolution repeated
            layers += [nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * cells**3, units))
""",
    ),
    (
        """def ae_arm(model, model_seed, channels, edge, units):""",
        """def ae_arm(model, model_seed, channels, edge, units, five=False):""",
    ),
    (
        """        model.encoder = FlatEncoder(channels, edge, units)
""",
        """        model.encoder = FlatEncoder(channels, edge, units, five)
""",
    ),
    (
        """    pool = ae_arm(model, seed, 2 if residual else 1, edge, int(a["content_units"]))
""",
        """    pool = ae_arm(model, seed, 2 if residual else 1, edge, int(a["content_units"]), a.get("fifth_conv") == "True")
""",
    ),
    (
        """        pool = ae_arm(model, args.model_seed, 2 if a.residual or a.cut_residual else 1, edge, units).to(a.device)
""",
        """        pool = ae_arm(
            model, args.model_seed, 2 if a.residual or a.cut_residual else 1, edge, units, a.fifth_conv
        ).to(a.device)
        if a.fifth_conv:  # stage 276
            print(f"fifth convolution: the map is {edge // 32}^3 cells of 64 channels", flush=True)
""",
    ),
    # 3. The loader.
    (
        '''def stacked_views(t1, flair, residuals, chosen, back):
    """(2B, channels, D, H, W) view-major images, with each view's residual as a second channel when it has one."""
    views = []
    for view, extra in zip((t1, flair), residuals):
        rows = [np.asarray(view[chosen], dtype=np.float32)[back]]
        if extra is not None:
            rows.append(np.asarray(extra[chosen], dtype=np.float32)[back])
        views.append(np.stack(rows, 1))
    return torch.from_numpy(np.concatenate(views))
''',
        '''LOADER_THREADS = 8
_LOADER = []


def stacked_views(t1, flair, residuals, indices, device):
    """(2B, channels, D, H, W) view-major float32 images on ``device``, with each view's residual as a second channel
    when it has one. Stage 276: each row is read in one of LOADER_THREADS threads in the bank's dtype and made float32
    on the device; the tensor equals stage 267's (rows read in sorted order, made float32 on the CPU, put back in
    order, then moved)."""
    from concurrent.futures import ThreadPoolExecutor

    if not _LOADER:
        _LOADER.append(ThreadPoolExecutor(LOADER_THREADS))
    sources = [[view] + ([extra] if extra is not None else []) for view, extra in zip((t1, flair), residuals)]
    indices = np.asarray(indices, dtype=np.int64)
    channels, b = len(sources[0]), len(indices)
    dtype = np.result_type(*[s.dtype for v in sources for s in v])
    buffer = torch.from_numpy(np.empty((2 * b, channels) + tuple(t1.shape[1:]), dtype=dtype))
    if torch.device(device).type == "cuda":
        buffer = buffer.pin_memory()
    out = buffer.numpy()

    def read(k):
        v, rest = divmod(k, b * channels)
        j, c = divmod(rest, channels)
        out[v * b + j, c] = sources[v][c][indices[j]]

    list(_LOADER[0].map(read, range(2 * b * channels)))
    return buffer.to(device).float()
''',
    ),
    (
        """    def images(self, indices, device):
        order = np.argsort(indices)
        return stacked_views(self.t1, self.flair, self.residuals, np.asarray(indices)[order], np.argsort(order)).to(
            device
        )
""",
        '''    def images(self, indices, device):
        return stacked_views(self.t1, self.flair, self.residuals, indices, device)


EXTRA_ORDER_SEED = 246


class JoinedBank:
    """--extra-bank (stage 246's, unchanged): two banks' rows as one set, in a fixed shuffled order, optionally only its
    first ``n`` rows. Index i is row order[i] of [the first bank's rows, then the second's]."""

    def __init__(self, main, extra, n=None):
        self.parts = (main, extra)
        self.t1 = main.t1
        self.vox = self.zc = None
        total = len(main) + len(extra)
        self.order = np.random.default_rng(EXTRA_ORDER_SEED).permutation(total)
        self.n = total if n is None else min(n, total)

    def __len__(self):
        return self.n

    def images(self, indices, device):
        rows = self.order[np.asarray(indices, dtype=np.int64)]
        first = len(self.parts[0])
        pieces, where = [], []
        for part, chosen, offset in ((self.parts[0], rows < first, 0), (self.parts[1], rows >= first, first)):
            if chosen.any():
                x = part.images(rows[chosen] - offset, device)
                pieces.append(x.reshape(2, int(chosen.sum()), *x.shape[1:]))
                where.append(np.flatnonzero(chosen))
        x = torch.cat(pieces, 1)
        back = torch.as_tensor(np.argsort(np.concatenate(where)), device=x.device)
        x = x[:, back]
        return x.reshape(-1, *x.shape[2:])


class KeptBank:
    """--extra-keep (stage 276): the listed rows of a bank, in the list's order."""

    def __init__(self, bank, rows):
        self.bank, self.rows = bank, np.asarray(rows, dtype=np.int64)
        self.t1 = bank.t1
        self.vox = self.zc = None

    def __len__(self):
        return len(self.rows)

    def images(self, indices, device):
        return self.bank.images(self.rows[np.asarray(indices, dtype=np.int64)], device)


def file_sha256(path, chunk=1 << 24):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def extra_arrays(t1key, residual):
    """The extra bank's arrays a run reads: its scans, and their residuals with --residual (stage 246's four)."""
    names = [f"train_{t1key}.npy", "train_flair.npy"]
    return names + ([f"train_{t1key}_res.npy", "train_flair_res.npy"] if residual else [])


def extra_digest(root, t1key, residual):
    """(rows, one sha256 over the sha256s of the arrays the run reads, in extra_arrays' order): stage 246's
    bank_digest when they are its four arrays."""
    import hashlib

    names = extra_arrays(t1key, residual)
    rows = {name: int(np.load(Path(root) / name, mmap_mode="r").shape[0]) for name in names}
    if len(set(rows.values())) != 1:
        raise SystemExit(f"the extra bank's arrays differ in rows: {rows}")
    combined = hashlib.sha256("".join(file_sha256(Path(root) / name) for name in names).encode()).hexdigest()
    return next(iter(rows.values())), combined


def kept_rows(path, n):
    """--extra-keep's rows (a 1-D integer .npy, ascending, unique, each below ``n``) and the file's sha256."""
    rows = np.load(path)
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or not len(rows):
        raise SystemExit(f"--extra-keep {path}: not a 1-D integer array of rows")
    if (np.diff(rows) <= 0).any() or rows[0] < 0 or rows[-1] >= n:
        raise SystemExit(f"--extra-keep {path}: rows must be ascending, unique and in 0..{n - 1}")
    return rows.astype(np.int64), file_sha256(path)


def resume_state(step, model, pool, optimizer, report, generators):
    """--resume (stage 276): what the run needs to continue after ``step``."""
    import random

    return {
        "step": step, "model": model.state_dict(), "pool": pool.state_dict(), "optimizer": optimizer.state_dict(),
        "generators": {k: g.bit_generator.state for k, g in generators.items()}, "numpy": np.random.get_state(),
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "history": report["history"],
    }


def resume_from(state, model, pool, optimizer, report, generators, steps, code_batches):
    """--resume (stage 276): put a run back as it stood after its last checkpoint; returns that step."""
    import random

    step = int(state["step"])
    if code_batches and step % code_batches:
        raise SystemExit(f"--resume: step {step} is not a multiple of --code-batches {code_batches}")
    if step >= steps:
        raise SystemExit(f"--resume: the run already reached step {step} of {steps}")
    model.load_state_dict(state["model"])
    pool.load_state_dict(state["pool"])
    optimizer.load_state_dict(state["optimizer"])
    for k, g in generators.items():
        g.bit_generator.state = state["generators"][k]
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    report["history"] = state["history"]
    print(f"resumed after step {step} from resume.pt: network, pool, optimiser, random generators and the log's"
          " history", flush=True)
    return step
''',
    ),
    # 4. The options and their checks.
    (
        """        help="The scan alone, from E512's start with the residual channel's weights removed (stage 267 R)",
    )
""",
        """        help="The scan alone, from E512's start with the residual channel's weights removed (stage 267 R)",
    )
    p.add_argument(
        "--fifth-conv", action="store_true", help="With --backbone ae: E512's fourth convolution repeated (stage 276)"
    )
    p.add_argument(
        "--extra-bank",
        type=Path,
        default=None,
        help="An extra bank whose training rows join the bank's training split (stages 246 and 276; off)",
    )
    p.add_argument(
        "--extra-keep", type=Path, default=None, help="A .npy of the extra bank's rows to keep (stage 276; off)"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Write resume.pt at each checkpoint; continue a run folder that holds one (stage 276)",
    )
""",
    ),
    (
        """    if a.cut_residual and a.residual:
        raise ValueError("--cut-residual removes the residual channel, so it cannot go with --residual")
""",
        """    if a.cut_residual and a.residual:
        raise ValueError("--cut-residual removes the residual channel, so it cannot go with --residual")
    if (a.fifth_conv or a.resume) and a.backbone != "ae":  # stage 276
        raise ValueError("--fifth-conv and --resume need --backbone ae")
    if a.extra_keep is not None and a.extra_bank is None:
        raise ValueError("--extra-keep needs --extra-bank")
    if a.extra_bank is not None:
        if not a.real or not (a.residual or a.cut_residual):
            raise ValueError("--extra-bank needs --real and --residual or --cut-residual (stages 246 and 276)")
        for name in extra_arrays(a.t1key, a.residual):
            if not (a.extra_bank / name).is_file():
                raise ValueError(f"--extra-bank {a.extra_bank} has no {name}")
        if a.extra_keep is not None:
            if not a.extra_keep.is_file():
                raise ValueError(f"--extra-keep {a.extra_keep} is not a file")
            kept_rows(a.extra_keep, int(np.load(a.extra_bank / f"train_{a.t1key}.npy", mmap_mode="r").shape[0]))
""",
    ),
    # 5. The run folder.
    (
        """    a.out.mkdir(parents=True, exist_ok=False)
    if a.t1key == "t1_04":
""",
        """    resuming = None
    if a.resume and (a.out / "resume.pt").is_file():  # stage 276: continue this run after its last checkpoint
        resuming = torch.load(a.out / "resume.pt", map_location="cpu", weights_only=False)
    else:
        a.out.mkdir(parents=True, exist_ok=False)
    if a.t1key == "t1_04":
""",
    ),
    # 6. The training set.
    (
        """    train = Bank(a.bank, "train", a.t1key, residual=a.residual, real=a.real)
    readout, volume = None, None
""",
        """    train = Bank(a.bank, "train", a.t1key, residual=a.residual, real=a.real)
    extra_info = None
    if a.extra_bank is not None:  # stages 246 and 276: the bank's training split and the extra rows as one training set
        n_bank, digest = extra_digest(a.extra_bank, a.t1key, a.residual)
        extra = Bank(a.extra_bank, "train", a.t1key, residual=a.residual, real=a.real)
        if extra.t1.shape[1:] != train.t1.shape[1:]:
            raise SystemExit(f"the extra bank's scans are {extra.t1.shape[1:]}, the bank's {train.t1.shape[1:]}")
        kept, kept_sha = (None, None) if a.extra_keep is None else kept_rows(a.extra_keep, n_bank)
        if kept is not None:
            extra = KeptBank(extra, kept)
        main_rows = len(train)
        train = JoinedBank(train, extra)
        extra_info = {"dir": str(a.extra_bank), "rows": int(n_bank), "sha256": digest,
                      "arrays": extra_arrays(a.t1key, a.residual), "kept": int(len(extra)),
                      "keep_file": None if kept is None else str(a.extra_keep), "keep_sha256": kept_sha,
                      "main_rows": int(main_rows), "order_seed": EXTRA_ORDER_SEED}
        print(
            f"extra bank: {n_bank} rows from {a.extra_bank} (sha256 {digest}); kept {len(extra)}"
            + ("" if kept is None else f" from {a.extra_keep} (sha256 {kept_sha})")
            + f"; training set {main_rows} + {len(extra)} = {len(train)} rows, order seed {EXTRA_ORDER_SEED}",
            flush=True,
        )
    readout, volume = None, None
""",
    ),
    (
        """    seen = Bank(a.bank, "train", a.t1key, len(test), a.residual, a.real) if a.real else None
""",
        """    seen = Bank(a.bank, "train", a.t1key, len(test), a.residual, a.real) if a.real else None
    if seen is not None and extra_info is not None:  # stage 246: the readouts' training subjects come from all rows
        seen_extra = Bank(a.extra_bank, "train", a.t1key, residual=a.residual, real=a.real)
        if a.extra_keep is not None:
            seen_extra = KeptBank(seen_extra, kept)
        seen = JoinedBank(Bank(a.bank, "train", a.t1key, residual=a.residual, real=a.real), seen_extra, n=len(test))
""",
    ),
    (
        """    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}
""",
        """    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}
    if extra_info is not None:
        report["extra_bank"] = extra_info
""",
    ),
    # 7. Resume, the loop and the log's time per step.
    (
        """    record(0, {})
    model.train()
    if pool is not None:
        pool.train()
    start = time.time()
    keep = {}
    last = {}
    for step in range(1, a.steps + 1):
""",
        """    first = 0
    if resuming is not None:  # stage 276
        first = resume_from(resuming, model, pool, optimizer, report, {"aug": aug, "rng": rng}, a.steps, a.code_batches)
        del resuming
    else:
        record(0, {})
    model.train()
    if pool is not None:
        pool.train()
    start = time.time()
    keep = {}
    last = {}
    for step in range(first + 1, a.steps + 1):
""",
    ),
    (
        """                f"{(time.time() - start) / step:.2f}s/step",
""",
        """                f"{(time.time() - start) / (step - first):.2f}s/step",
""",
    ),
    (
        """            if a.keep_checkpoints:
                torch.save(state, a.out / f"model_{step:05d}.pt")
    print("DONE", flush=True)
""",
        """            if a.keep_checkpoints:
                torch.save(state, a.out / f"model_{step:05d}.pt")
            if a.resume:  # stage 276: written whole, then put in place
                torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}),
                           a.out / "resume.tmp")
                (a.out / "resume.tmp").replace(a.out / "resume.pt")
    print("DONE", flush=True)
""",
    ),
]


def main():
    text = SOURCE.read_text()
    if hashlib.sha256(text.encode()).hexdigest()[:12] != SOURCE_SHA:
        raise SystemExit(f"{SOURCE} is not stage 267's copy {SOURCE_SHA}")
    for i, (old, new) in enumerate(EDITS):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"edit {i}: found {n} times")
        text = text.replace(old, new)
    out = HERE / "warm.py"
    out.write_text(text)
    print(f"wrote {out} ({hashlib.sha256(text.encode()).hexdigest()[:12]}), {len(EDITS)} edits")


if __name__ == "__main__":
    main()
