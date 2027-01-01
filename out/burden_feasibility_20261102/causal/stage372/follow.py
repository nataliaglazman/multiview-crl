"""Apply the unchanged stage 372 measurement to additional saved models."""
import sys

import volume

HERE = volume.HERE
ARMS = {"e100": "codebatch100_predict1", "harm": "codebatch_predict1_harm1",
        "tau1": "codebatch_predict1_tau1"}
SEEDS = [42, 2, 3, 4, 5]


def runs():
    for arm, training in ARMS.items():
        for seed in SEEDS:
            suffix = "" if seed == 42 else f"_s{seed}"
            stem = volume.STEM.replace("codebatch_predict1", training)
            yield f"{arm}_{seed}", volume.D / "runs" / f"{stem}_c8_20k{suffix}"


if __name__ == "__main__":
    # Change only the input roster and output directory.
    volume.runs = runs
    volume.HERE = HERE / "more"
    volume.HERE.mkdir(exist_ok=True)
    if sys.argv[1:] == ["replay"]:
        import replay
        replay.main()
    else:
        volume.main()
