"""Read group statistics alone from the six stage 313 summaries, using Python's standard library."""

from pathlib import Path
import sys
import zipfile

PARTS = Path("/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/stage313/score/parts")
FIELDS = ("kind", "how", "names", "r2", "boot", "held", "n")


def send(parts, stream):
    with zipfile.ZipFile(stream, "w") as output:
        for kind in ("R1", "P1t", "P1"):
            for how in ("both", "average"):
                key = f"{kind}_{how}"
                with zipfile.ZipFile(parts / f"read_{key}.npz") as src:
                    for field in FIELDS:
                        output.writestr(f"{key}_{field}.npy", src.read(field + ".npy"))


def send_bias(parts, stream):
    """Only model labels, measure names, estimator names, a count and aggregate bias."""
    with zipfile.ZipFile(stream, "w") as output:
        for code in ("R1_side", "R1_average", "P1t_side"):
            for chunk in range(6):
                key = f"{code}_{chunk}"
                with zipfile.ZipFile(parts / f"bias_{key}of6.npz") as src:
                    for field in ("names", "labels", "ways", "held", "bias"):
                        output.writestr(f"{key}_{field}.npy", src.read(field + ".npy"))


if __name__ == "__main__":
    if "--bias" in sys.argv:
        send_bias(PARTS.parents[2] / "stage328/parts", sys.stdout.buffer)
    else:
        send(PARTS, sys.stdout.buffer)
