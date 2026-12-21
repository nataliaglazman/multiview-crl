"""Stage 288 (rules in causal/stage288/NOTES.md, written 21 Dec before any of its runs or code): each autoencoder's
reconstruction loss on every split, recomputed from its saved weights with stage 175's train_ae.py (its network, its
loss and its validation function, unchanged). The validation split's value is gate G_A (it must equal the value the
run's training.json records); the test split's is rule L's measure. Aggregates only.

    python ae_loss288.py BANK OUT.json RUN_DIR [RUN_DIR ...] [--device cuda]

Each RUN_DIR holds stage 175's training.json and models.pt (one state per view). PYTHONPATH must reach stage175/.
"""
import argparse
import json
import time
from pathlib import Path

import torch

import train_ae

SPLITS = ("train", "val", "test")


def network(units, edge, state, device):
    """train_ae's Autoencoder at the run's width and edge, with the saved weights."""
    train_ae.UNITS, train_ae.EDGE, train_ae.CELLS = units, edge, edge // 16
    model = train_ae.Autoencoder()
    model.load_state_dict(state)
    return model.to(device).eval()


def run_losses(bank, run, device):
    record = json.loads((run / "training.json").read_text())
    units, edge = int(record["units"]), int(record["edge"])
    states = torch.load(run / "models.pt", map_location="cpu")
    out = {"units": units, "edge": edge, "seed": record["seed"], "views": {}}
    for view in train_ae.VIEWS:
        model = network(units, edge, states[view], device)
        losses = {}
        for split in SPLITS:
            train_ae.EDGE = edge  # images() checks the stored volumes against the module's edge
            volumes = train_ae.images(bank / f"{split}_{view}.npy")
            losses[split] = train_ae.validation(model, volumes, device)
        recorded = float(record["views"][view]["validation_loss"])
        out["views"][view] = {**losses, "recorded_val": recorded, "val_gap": abs(losses["val"] - recorded),
                              "epoch": record["views"][view]["epoch"],
                              "epochs_run": record["views"][view]["epochs_run"],
                              "stopped": record["views"][view]["stopped"]}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    result = {}
    for run in a.runs:
        t = time.time()
        result[run.name] = run_losses(a.bank, run, a.device)
        v = result[run.name]["views"]
        print(f"{run.name}: " + "; ".join(f"{view} train {v[view]['train']:.5f} val {v[view]['val']:.5f} (recorded "
                                          f"{v[view]['recorded_val']:.5f}) test {v[view]['test']:.5f}" for view in v)
              + f" ({time.time() - t:.0f} s)", flush=True)
        a.out.write_text(json.dumps(result, indent=1))
    print(f"AE LOSSES {a.out}", flush=True)


if __name__ == "__main__":
    main()
