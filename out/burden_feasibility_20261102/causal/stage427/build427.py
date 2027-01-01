"""Stage 427: stage 313's 1 mm autoencoder trainer (one scan type at a time) with own-scan small matches added; writes warm.py.   python build427.py STAGE313/warm.py OUT"""
import hashlib
import sys
from pathlib import Path

SOURCE = "dce3bcec9fd4"


def build(source):
    if hashlib.sha256(source).hexdigest()[:12] != SOURCE:
        raise SystemExit("REFUSED: not stage 313's trainer")
    text = source.decode()

    def swap(was, now):
        nonlocal text
        if text.count(was) != 1:
            raise SystemExit(f"REFUSED: {text.count(was)} places for {was!r}")
        text = text.replace(was, now)

    line = "    parameters = [q for q in model.parameters() if q.requires_grad]\n"
    swap(line, "    import local427  # stage 427\n    small = local427.prepare(model, units, a)\n" + line)
    swap("            optimizer = torch.optim.AdamW(parameters, lr=args.lr)\n", "            optimizer = torch.optim.AdamW([*parameters, *small.parameters()], lr=args.lr)  # stage 427: the heads too\n")
    line = "        torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)\n"
    swap(line, line + "        torch.nn.utils.clip_grad_norm_(small.parameters(), args.grad_clip)  # stage 427: the heads by themselves\n")
    line = '    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}\n'
    swap(line, line + '    report["args"]["small_matches"] = local427.settings()  # stage 427\n')
    line = '        report["history"].append(row)\n'
    swap(line, '        row["small"] = local427.look(small, model, pool, {"validation": test, "training": train}, units, a.device, lambda y, g: jitter(y, a.jitter, a.rotate, g))  # stage 427\n'
         '        print(f"step {step:5d} small matches {row[\'small\']}", flush=True)\n' + line)
    swap("            b, codes, parts = len(indices), [], []\n", "            b, codes, parts = len(indices), [], []\n            small.begin(step)  # stage 427\n")
    swap("                part = recon_loss(recon[v](code[:, :units]), clean[own, :1]) / 2\n",
         "                used = code[:, :units]  # stage 427: one tensor for both losses, so that each one's gradient at the code can be taken\n                part = recon_loss(recon[v](used), clean[own, :1]) / 2\n")
    swap("                (recon_w * part).backward()\n",
         "                own_loss = small.add(recon_w * part, v, used, (model.encoder, model.encoder_v1)[v], clean[own])  # stage 427\n                own_loss.backward()\n")
    swap('"recon": sum(parts)}\n', '"recon": sum(parts), "small": small.end()}  # stage 427\n')
    line = '            state = {"model": model.state_dict(), "step": step}\n'
    swap(line, line + '            state["small"] = small.state_dict()  # stage 427; not read by any export\n')
    # a stopped run goes on: the heads and the weight are kept too, and a save every 1,000 steps (as stage 421)
    save = 'torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}, recon, recon_w),\n                           a.out / "resume.tmp")\n                (a.out / "resume.tmp").replace(a.out / "resume.pt")\n'
    mine = 'torch.save({**resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}, recon, recon_w), "small": small.state_dict(), "small_matches": local427.settings()},\n                       a.out / "resume.tmp")\n'
    swap(save, mine.replace("\n                       a", "\n                           a") + '                (a.out / "resume.tmp").replace(a.out / "resume.pt")\n'
         "        elif a.resume and step % local427.SAVE == 0:\n            " + mine + '            (a.out / "resume.tmp").replace(a.out / "resume.pt")\n')
    line = "        first = resume_from(resuming, "
    swap(line, '        if resuming.get("small_matches") != local427.settings():\n            raise SystemExit("--resume: the saved run had other small matches")\n        small.load_state_dict(resuming["small"])  # stage 427\n' + line)
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(build(Path(sys.argv[1]).read_bytes()))
