"""Stage 157 step 3's smoke reading (rules in HANDOFF section 6): the peak GPU memory against the card's, and seconds
per step. If the peak is above 90% of the card's memory, step 3 stops and returns to the user (no change of batch size,
precision or network without new rules). The rest is described: a seed's projected hours from the training rate,
a neighbourhood rebuild and an evaluation, each estimated from the two parts.

The smoke run is 200 steps of seed 42, evaluating every 100: part 1 stops after step 100's evaluation, part 2 resumes
there. warm157.py prints the mean seconds per step since its own start every 50 steps, so part 2's step-200 figure is
the bare training rate (no rebuild falls in 101-200), part 1's step-100 figure adds the step-1 rebuild, and the
difference in wall time between the parts is one evaluation and that rebuild (both load the same network and bank).

    python smoke_read.py OUT.json --log RUN.log --parts P1.json P2.json --gpu GPU.csv --export-seconds S --resume-bytes B
"""

import argparse
import json
import re
from pathlib import Path

LIMIT = 0.90
STEPS, EVERY, CODE_BATCHES = 20000, 2000, 500
RATE = re.compile(r"^step\s+(\d+) .* ([0-9.]+)s/step$")


def rates(log_text):
    """(part, step) -> the printed mean seconds per step; a 'resumed from step' line starts part 2."""
    part, out = 1, {}
    for line in log_text.splitlines():
        if line.startswith("resumed from step"):
            part = 2
        m = RATE.match(line.strip())
        if m:
            out[(part, int(m.group(1)))] = float(m.group(2))
    return out


def gpu_peak(csv_text):
    """(peak used MiB, card total MiB, samples) from nvidia-smi's timestamp, used, total rows."""
    used, total = [], []
    for row in csv_text.splitlines():
        cells = [c.strip() for c in row.split(",")]
        if len(cells) == 3 and cells[1].isdigit() and cells[2].isdigit():
            used.append(int(cells[1]))
            total.append(int(cells[2]))
    return (max(used), max(total), len(used)) if used else (None, None, 0)


def read(log_text, parts, csv_text, export_seconds, resume_bytes):
    r = rates(log_text)
    if (2, 200) not in r or (1, 100) not in r:
        raise ValueError("the smoke log lacks part 1's step-100 or part 2's step-200 rate")
    rate = r[(2, 200)]
    rebuild = max(0.0, 100 * (r[(1, 100)] - rate))
    evaluation = max(0.0, parts[0]["wall_s"] - parts[1]["wall_s"] - rebuild)
    peak, total, samples = gpu_peak(csv_text)
    source = "nvidia-smi, every 5 s"
    if peak is None:  # torch's own peak, without the CUDA context: a floor on the card's use
        peak = max(p["peak_reserved_gib"] for p in parts) * 1024
        total = parts[0]["total_gib"] * 1024
        source = "torch's peak reserved (no nvidia-smi samples): the CUDA context is not counted"
    share = peak / total
    verdict = (f"stop: the peak is above {LIMIT:.0%} of the card; step 3 returns to the user" if share > LIMIT
               else f"passes: the peak is within {LIMIT:.0%} of the card")
    seconds = STEPS * rate + (STEPS // CODE_BATCHES) * rebuild + (STEPS // EVERY + 1) * evaluation + export_seconds
    return {
        "card": parts[0].get("card"),
        "card_gib": round(total / 1024, 2),
        "peak_gib": round(peak / 1024, 2),
        "peak_share": round(share, 3),
        "peak_source": source,
        "gpu_samples": samples,
        "torch_peak_reserved_gib": [p.get("peak_reserved_gib") for p in parts],
        "torch_peak_allocated_gib": [p.get("peak_allocated_gib") for p in parts],
        "rule": verdict,
        "described": {
            "seconds_per_step": rate,
            "rebuild_s": round(rebuild, 1),
            "evaluation_s": round(evaluation, 1),
            "export_s": export_seconds,
            "resume_pt_gib": round(resume_bytes / 2**30, 2),
            "part_wall_s": [p["wall_s"] for p in parts],
            "printed_rates": {f"part{k[0]}_step{k[1]}": v for k, v in sorted(r.items())},
            "projected_hours_per_seed": round(seconds / 3600, 1),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--parts", type=Path, nargs=2, required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--export-seconds", type=float, required=True)
    p.add_argument("--resume-bytes", type=int, required=True)
    a = p.parse_args()
    result = read(a.log.read_text(), [json.loads(f.read_text()) for f in a.parts], a.gpu.read_text(),
                  a.export_seconds, a.resume_bytes)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print("smoke:", result["rule"], f"(peak {result['peak_gib']} of {result['card_gib']} GiB);",
          f"{result['described']['seconds_per_step']} s/step, about "
          f"{result['described']['projected_hours_per_seed']} h per seed", flush=True)


if __name__ == "__main__":
    main()
