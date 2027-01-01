"""Generate a private trainer alongside the new files. The study trainer is read-only."""

import hashlib
import sys
from pathlib import Path


def build(source):
    if hashlib.sha256(source).hexdigest() != "7722db0a2a5e647b99a80869362c57c0075b493bea1667860521cf0597cf28ec":
        raise ValueError("expected the checked 1 mm trainer")
    text = source.decode()

    def insert(marker, lines):
        nonlocal text
        if text.count(marker) != 1:
            raise ValueError(marker)
        text = text.replace(marker, lines + "\n" + marker)

    insert(
        "    parameters = [q for q in model.parameters() if q.requires_grad]",
        """
    import detail402
    detail, sites = detail402.prepare(train, units, a)
""".strip(
            "\n"
        ),
    )
    insert(
        "    if pool is not None:\n        parameters += list(pool.parameters())",
        "    parameters += list(detail.parameters())",
    )
    insert(
        '    if extra_info is not None:\n        report["extra_bank"]',
        """
    report["detail402"] = dict(weight=detail402.WEIGHT, draws=detail402.DRAWS)
""".strip(
            "\n"
        ),
    )
    insert("        first = resume_from(resuming,", '        detail.load_state_dict(resuming["detail402"])')
    insert(
        "        optimizer.zero_grad(set_to_none=True)\n        loss.backward()",
        """
        rows402 = torch.as_tensor(indices, dtype=torch.long, device=a.device)
        terms["detail402"] = detail(pair, rows402, sites[step - 1])
        loss = loss + detail402.WEIGHT * terms["detail402"]
""".strip(
            "\n"
        ),
    )
    old = 'torch.save(resume_state(step, model, pool, optimizer, report, {"aug": aug, "rng": rng}),'
    if text.count(old) != 1:
        raise ValueError("checkpoint code changed")
    return text.replace(old, old[:-1] + ' | {"detail402": detail.state_dict()},')


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    dst.write_text(build(src.read_bytes()))
