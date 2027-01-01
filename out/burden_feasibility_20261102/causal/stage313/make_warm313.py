"""Makes stage 313's trainer copy (warm.py here) from stage 276's (7722db0a2a5e): every change is an exact replacement that
must match once. Rules in causal/stage313/NOTES.md (gate C). Two repairs for the matching autoencoder (--recon-only):

  1. resume.pt also keeps the decoders, and a run that continues gets them back. Stage 276's copy kept only the encoders,
     so a restarted autoencoder run would have gone on with new, untrained decoders.
  2. --one-scan-type-at-a-time: T1's network and decoder run forward and backward, then FLAIR's. The two share no weights,
     so the gradient is the same; it needs about 19 GiB in place of about 30.

  python causal/stage313/make_warm313.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage276" / "warm.py"
SOURCE_SHA = "7722db0a2a5e"

EDITS = [
    # 1. The docstring.
    (
        """Stage 276's copy of stage 267's (cee2a4d38d02; rules in causal/stage276/NOTES.md), with four options, all off by
""",
        """Stage 313's copy of stage 276's (7722db0a2a5e; rules in causal/stage313/NOTES.md) adds two things for --recon-only,
and with neither in use it trains exactly as stage 276's copy does (check_copy313.py compares them):

  --resume      resume.pt also keeps the decoders, and a run that continues gets them back.
  --one-scan-type-at-a-time  with --recon-only and --backbone ae: T1's network and decoder run forward and backward, then
                FLAIR's. The two share no weights, so the gradient is the same; it needs less memory.

Stage 276's copy of stage 267's (cee2a4d38d02; rules in causal/stage276/NOTES.md), with four options, all off by
""",
    ),
    # 2. Saving the decoders.
    (
        "def resume_state(step, model, pool, optimizer, report, generators):\n",
        "def resume_state(step, model, pool, optimizer, report, generators, recon=None, recon_w=None):\n",
    ),
    (
        """        "history": report["history"],
    }
""",
        """        "history": report["history"],
        "recon": None if recon is None else {"decoders": recon.state_dict(), "weight": recon_w},  # stage 313
    }
""",
    ),
    # 3. Loading them.
    (
        "def resume_from(state, model, pool, optimizer, report, generators, steps, code_batches):\n",
        "def resume_from(state, model, pool, optimizer, report, generators, steps, code_batches, recon=None):\n",
    ),
    (
        """    optimizer.load_state_dict(state["optimizer"])
    for k, g in generators.items():
""",
        """    if recon is not None:  # stage 313: before the optimiser, whose state is matched to the weights in order
        if state.get("recon") is None:
            raise SystemExit("--resume: resume.pt holds no decoders")
        recon.load_state_dict(state["recon"]["decoders"])
        print("resumed the decoders too", flush=True)
    optimizer.load_state_dict(state["optimizer"])
    for k, g in generators.items():
""",
    ),
    (
        '        first = resume_from(resuming, model, pool, optimizer, report, {"aug": aug, "rng": rng}, a.steps, a.code_batches)\n',
        '        first = resume_from(resuming, model, pool, optimizer, report, {"aug": aug, "rng": rng}, a.steps, a.code_batches,\n'
        "                            recon)\n",
    ),
    (
        """                torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}),
""",
        """                torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}, recon, recon_w),
""",
    ),
    # 4. The option and its checks.
    (
        """    if (a.fifth_conv or a.resume) and a.backbone != "ae":  # stage 276
""",
        """    if a.one_scan_type_at_a_time and not (a.recon_only and a.backbone == "ae"):  # stage 313
        raise ValueError("--one-scan-type-at-a-time needs --recon-only and --backbone ae")
    if (a.fifth_conv or a.resume) and a.backbone != "ae":  # stage 276
""",
    ),
    (
        """        "--resume",
""",
        """        "--one-scan-type-at-a-time",
        action="store_true",
        help="With --recon-only: T1's network and decoder forward and backward, then FLAIR's (stage 313)",
    )
    p.add_argument(
        "--resume",
""",
    ),
    (
        """            print("reconstruction only (stage 222 A; stage 228 P with --backbone ae): the global InfoNCE is logged and"
                  " trains nothing", flush=True)
""",
        """            print("reconstruction only (stage 222 A; stage 228 P with --backbone ae): the global InfoNCE is logged and"
                  " trains nothing", flush=True)
        if a.one_scan_type_at_a_time:  # stage 313
            print("one scan type at a time: T1's network and decoder, then FLAIR's", flush=True)
""",
    ),
    # 5. The step.
    (
        """        elif pool is None:
            _, loss, terms = T.training_objective(model, x, args, sim, crit, x[:, :1] != 0)
""",
        """        elif a.one_scan_type_at_a_time:  # stage 313: the same loss and gradient as below, one network at a time
            optimizer.zero_grad(set_to_none=True)
            b, codes, parts = len(indices), [], []
            for v in range(2):
                own = slice(v * b, (v + 1) * b)
                code = pool.pooled_view(model._encode(x[own], 1, v), v)
                part = recon_loss(recon[v](code[:, :units]), clean[own, :1]) / 2
                (recon_w * part).backward()
                codes.append(code.detach())
                parts.append(part.detach())
            code = torch.cat(codes)
            pair = torch.stack(code[:, :units].chunk(2))
            terms = {"global": T.contrastive_loss(code, model, args, sim, crit, None), "recon": sum(parts)}
        elif pool is None:
            _, loss, terms = T.training_objective(model, x, args, sim, crit, x[:, :1] != 0)
""",
    ),
    (
        """        if recon is not None:  # stage 206: each view's exported code rebuilds its own clean scan
            b = len(indices)
""",
        """        if recon is not None and not a.one_scan_type_at_a_time:  # stage 206: each view's exported code rebuilds its own clean scan
            b = len(indices)
""",
    ),
    (
        """        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if a.predict_batches == "uniform" or harmonic is not None:
""",
        """        if not a.one_scan_type_at_a_time:  # stage 313: that branch has done both already
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        if a.predict_batches == "uniform" or harmonic is not None:
""",
    ),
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
    print("wrote", HERE / "warm.py", hashlib.sha256(text.encode()).hexdigest()[:12], len(EDITS), "edits")


if __name__ == "__main__":
    main()
