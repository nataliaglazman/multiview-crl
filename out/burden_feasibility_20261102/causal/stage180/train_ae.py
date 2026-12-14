"""Stage 157 step 2 (rules in HANDOFF section 6, written 8 Dec about 09:35, before this ran): stage 144's
train_ae.py (50802dca847a) on the 1 mm bank, with three changes.
- The edge is 192 (--edge; 96 for the 2 mm bank), so the four stride-2 convolutions end at 12^3 and the linear maps
  take and give 64 * 12^3 = 110,592 values.
- The code has 20 units (--units; stage 144: 14), the user's choice of 8 Dec, matching the contrastive code.
- The scans are held as stored (float16; on the GPU for the training split) and turned into float32 one batch at a
  time: at 1 mm the float32 training split is about 32 GB per view. float16 to float32 is exact, so the numbers are
  those of converting first.
Everything else is stage 144's: one network per view, the loss, AdamW at 1e-3, batch 32, the seed, at most
--max-epochs, stopping once --patience epochs bring no new low, the untrained network at its starting weights, and
the export format. With --edge 96 --units 14 it is stage 144's training.

Writes models.pt, trained.npz, untrained.npz and training.json.

    python train_ae.py BANK OUT [--seed 42] [--max-epochs 1000] [--patience 50] [--device cuda]
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

UNITS = 20  # stage 144: 14 (--units)
EDGE = 192  # stage 144: 96; stage 120: 64 (--edge)
CELLS = EDGE // 16  # after four stride-2 convolutions: 12 (stage 144: 6)
SPLITS = ("train", "val", "test")
VIEWS = ("t1", "flair")


class Autoencoder(nn.Module):
    """EDGE^3 -> UNITS values -> EDGE^3: four stride-2 convolutions down to CELLS^3, one linear map, and the mirror."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * CELLS**3, UNITS),
        )
        self.decoder = nn.Sequential(
            nn.Linear(UNITS, 64 * CELLS**3), nn.GELU(), nn.Unflatten(1, (64, CELLS, CELLS, CELLS)),
            nn.ConvTranspose3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def images(path):
    """A split's scans as stored, (subject, 1, EDGE, EDGE, EDGE) float16 (stage 144: float32)."""
    volumes = np.load(path, mmap_mode="r")
    if volumes.ndim != 4 or volumes.shape[1:] != (EDGE,) * 3 or volumes.dtype != np.float16:
        raise ValueError(f"{path}: expected (subject, {EDGE}, {EDGE}, {EDGE}) float16")
    if not len(volumes):
        return torch.zeros((0, 1) + (EDGE,) * 3, dtype=torch.float16)
    return torch.cat([torch.tensor(np.asarray(volumes[i:i + 32])).unsqueeze(1) for i in range(0, len(volumes), 32)])


def loss(model, x):
    # The follow-up's loss: averaged within subject so larger foregrounds do not receive larger weights.
    weight = (x != 0).to(x.dtype) + 0.1
    return (((model(x) - x).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


def validation(model, volumes, device):
    model.eval()
    with torch.no_grad():
        return sum(len(x) * loss(model, x.to(device).float()).item() for x in volumes.split(32)) / len(volumes)


def encode(net, volumes, device):
    with torch.no_grad():
        parts = [net.encoder(x.to(device).float()).cpu().numpy() for x in volumes.split(32)]
    return np.concatenate(parts) if parts else np.zeros((0, UNITS), dtype=np.float32)


def fit(data, seed, max_epochs, patience, device):
    torch.manual_seed(seed)
    model = Autoencoder().to(device)
    twin = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train = data["train"].to(device)
    order = torch.Generator().manual_seed(seed)
    best, best_epoch, weights, curve, stopped = float("inf"), 0, None, [], "cap"
    for epoch in range(1, max_epochs + 1):
        model.train()
        for index in torch.randperm(len(train), generator=order).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss(model, train[index.to(train.device)].float()).backward()
            optimizer.step()
        val = validation(model, data["val"], device)
        curve.append(round(val, 6))
        if val < best:
            best, best_epoch, weights = val, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            stopped = "patience"
            break
    if weights is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(weights)
    model.eval()
    codes = [{split: encode(net, volumes, device) for split, volumes in data.items()} for net in (model, twin)]
    metrics = {"epoch": best_epoch, "validation_loss": best, "epochs_run": len(curve), "stopped": stopped,
               "curve": curve}
    return codes, metrics, weights


def train(bank, out, seed, max_epochs, patience, device):
    ids = {f"ids_{split}": np.load(bank / f"{split}_ids.npy", allow_pickle=True).astype(str) for split in SPLITS}
    exports = [{f"code_{split}": [] for split in SPLITS} for _ in range(2)]
    metrics, weights = {}, {}
    for view in VIEWS:
        data = {split: images(bank / f"{split}_{view}.npy") for split in SPLITS}
        for split, volumes in data.items():
            if len(volumes) != len(ids[f"ids_{split}"]):
                raise ValueError(f"{view}/{split}: images and subject IDs differ in number")
        codes, metrics[view], weights[view] = fit(data, seed, max_epochs, patience, device)
        for export, view_codes in zip(exports, codes):
            for split, values in view_codes.items():
                export[f"code_{split}"].append(values)
        print(view, {k: v for k, v in metrics[view].items() if k != "curve"}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out / "models.pt")
    for name, export in zip(("trained", "untrained"), exports):
        np.savez_compressed(out / f"{name}.npz", **ids, **{k: np.stack(v) for k, v in export.items()})
    (out / "training.json").write_text(json.dumps(
        {"seed": seed, "units": UNITS, "edge": EDGE, "max_epochs": max_epochs, "patience": patience, "views": metrics},
        indent=2) + "\n")


def main():
    global UNITS, EDGE, CELLS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--units", type=int, default=UNITS)
    parser.add_argument("--edge", type=int, choices=(96, 192), default=EDGE)
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")
    if args.units < 1:
        parser.error("--units must be positive")
    UNITS, EDGE, CELLS = args.units, args.edge, args.edge // 16
    train(args.bank, args.out, args.seed, args.max_epochs, args.patience, args.device)


if __name__ == "__main__":
    main()
