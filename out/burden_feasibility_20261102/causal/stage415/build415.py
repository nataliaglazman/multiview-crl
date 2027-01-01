"""Stage 415: stage 301's trainer with the small matches added; writes warm.py beside this file.   python build415.py STAGE301/warm.py OUT"""
import hashlib
import sys
from pathlib import Path

SOURCE = "74919e5963e4"


def build(source):
    if hashlib.sha256(source).hexdigest()[:12] != SOURCE:
        raise SystemExit("REFUSED: not stage 301's trainer")
    text = source.decode()

    def put(marker, new, after=False):
        nonlocal text
        if text.count(marker) != 1:
            raise SystemExit(f"REFUSED: {text.count(marker)} places for {marker!r}")
        text = text.replace(marker, marker + new if after else new + marker)

    put("    parameters = [q for q in model.parameters() if q.requires_grad]\n", "    import local415  # stage 415\n    small = local415.prepare(model, units, a)\n")
    put("            optimizer = torch.optim.AdamW(parameters, lr=args.lr)\n    sim, crit", "            parameters_and_heads = [*parameters, *small.parameters()]  # stage 415\n")
    text = text.replace("            optimizer = torch.optim.AdamW(parameters, lr=args.lr)\n    sim, crit", "            optimizer = torch.optim.AdamW(parameters_and_heads, lr=args.lr)\n    sim, crit")
    put("        torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip)\n", "        torch.nn.utils.clip_grad_norm_(small.parameters(), args.grad_clip)  # stage 415: the heads by themselves\n", True)
    put('    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}\n', '    report["args"]["small_matches"] = str(local415.WEIGHT)  # stage 415: a resume must agree\n', True)
    put('        report["history"].append(row)\n', '        row["small"] = local415.look(small, model, pool, {"validation": test, "training": train}, units, a.device)  # stage 415\n'
        '        print(f"step {step:5d} small matches {row[\'small\']}", flush=True)\n')
    put('        "recon": recon,\n    }\n    resume_parts = {', '        "small": small,\n')
    put("        else:\n            h = model._encode(x, 2, None)\n            code = pool(h)\n", "", True)
    text = text.replace("        else:\n            h = model._encode(x, 2, None)\n            code = pool(h)\n",
                        "        else:\n            small.on = True  # stage 415: keep the 8 mm layer of this pass\n            h = model._encode(x, 2, None)\n            small.on = False\n            code = pool(h)\n")
    put("        if a.decorrelate:\n            terms[\"decor\"]", '        terms["small"] = small(pair)  # stage 415\n        loss = loss + local415.WEIGHT * terms["small"]\n')
    put('            state = {"model": model.state_dict(), "step": step}\n', '            state["small"] = small.state_dict()  # stage 415; not read by any export\n', True)
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(build(Path(sys.argv[1]).read_bytes()))
