"""Stage 421: stage 276's 1 mm trainer with stage 415's small matches added; writes warm.py.   python build421.py STAGE276/warm.py OUT"""
import hashlib
import sys
from pathlib import Path

SOURCE = "7722db0a2a5e"


def build(source):
    if hashlib.sha256(source).hexdigest()[:12] != SOURCE:
        raise SystemExit("REFUSED: not stage 276's trainer")
    text = source.decode()

    def swap(was, now):
        nonlocal text
        if text.count(was) != 1:
            raise SystemExit(f"REFUSED: {text.count(was)} places for {was!r}")
        text = text.replace(was, now)

    line = "    parameters = [q for q in model.parameters() if q.requires_grad]\n"
    swap(line, "    import local421  # stage 421\n    small = local421.prepare(model, units, a)\n" + line)
    swap("            optimizer = torch.optim.AdamW(parameters, lr=args.lr)\n", "            optimizer = torch.optim.AdamW([*parameters, *small.parameters()], lr=args.lr)  # stage 421: the heads too\n")
    line = "        torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)\n"
    swap(line, line + "        torch.nn.utils.clip_grad_norm_(small.parameters(), args.grad_clip)  # stage 421: the heads by themselves\n")
    line = '    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}\n'
    swap(line, line + '    report["args"]["small_matches"] = str(local421.WEIGHT)  # stage 421\n')
    line = '        report["history"].append(row)\n'
    swap(line, '        row["small"] = local421.look(small, model, pool, {"validation": test, "training": train}, units, a.device)  # stage 421\n'
         '        print(f"step {step:5d} small matches {row[\'small\']}", flush=True)\n' + line)
    swap("            h = model._encode(x, 2, None)\n            code = pool(h)\n            pair = ",
         "            small.on = True  # stage 421: keep the 8 mm layer of this pass\n            h = model._encode(x, 2, None)\n            small.on = False\n            code = pool(h)\n            pair = ")
    line = '        if a.decorrelate:\n            terms["decor"]'
    swap(line, '        terms["small"] = small(pair)  # stage 421\n        loss = loss + local421.WEIGHT * terms["small"]\n' + line)
    line = '            state = {"model": model.state_dict(), "step": step}\n'
    swap(line, line + '            state["small"] = small.state_dict()  # stage 421; not read by any export\n')
    # a stopped run goes on: the heads are kept too, and a save every 1,000 steps in place of 2,000 (a multiple of --code-batches, as stage 276's resume needs)
    save = 'torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}),\n                           a.out / "resume.tmp")\n                (a.out / "resume.tmp").replace(a.out / "resume.pt")\n'
    mine = 'torch.save({**resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}), "small": small.state_dict(), "small_matches": str(local421.WEIGHT)},\n                       a.out / "resume.tmp")\n'
    swap(save, mine.replace("\n                       a", "\n                           a") + '                (a.out / "resume.tmp").replace(a.out / "resume.pt")\n'
         "        elif a.resume and step % local421.SAVE == 0:\n            " + mine + '            (a.out / "resume.tmp").replace(a.out / "resume.pt")\n')
    line = "        first = resume_from(resuming, "
    swap(line, '        if resuming.get("small_matches") != str(local421.WEIGHT):\n            raise SystemExit("--resume: the saved run had other small matches")\n        small.load_state_dict(resuming["small"])  # stage 421\n' + line)
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(build(Path(sys.argv[1]).read_bytes()))
