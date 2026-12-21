"""Load a stage 267 R checkpoint and audit branch-specific parameter updates."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn


def groups(model):
    result = {}
    if model.encoder is model.encoder_v1:
        raise ValueError("expected separate encoders")
    for view, encoder in (("T1", model.encoder), ("FLAIR", model.encoder_v1)):
        convs = [m for m in encoder.net if isinstance(m, nn.Conv3d)]
        linear = [m for m in encoder.net if isinstance(m, nn.Linear)]
        if len(convs) != 4 or len(linear) != 1 or encoder.net[-1] is not linear[0]:
            raise ValueError("expected four convolutions followed by the final linear map")
        result[f"{view}_conv"] = [p for m in convs for p in m.parameters()]
        result[f"{view}_head"] = list(linear[0].parameters())
        all_params = result[f"{view}_conv"] + result[f"{view}_head"]
        if {id(p) for p in encoder.parameters()} != {id(p) for p in all_params}:
            raise ValueError("unexpected encoder parameters")
    return result


def active_group(name, arm):
    return arm == "F" or (arm == "H" and name.endswith("_head")) or (
        arm == "C" and name.endswith("_conv")
    )


def configure(model, arm):
    if arm not in ("H", "C", "F"):
        raise ValueError("expected H (head), C (convolutions), or F (full)")
    parts = groups(model)
    model.requires_grad_(False)
    for name, params in parts.items():
        for p in params:
            p.requires_grad_(active_group(name, arm))
            p.grad = None
    return parts


def snapshot(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()}


def audit(model, before, arm, require_change):
    """Verify actual parameters, including biases; measure changes by view and group."""
    parts = groups(model)
    names = {id(p): name for name, p in model.named_parameters()}
    used = set()
    report = {}
    for name, params in parts.items():
        used.update(id(p) for p in params)
        active = active_group(name, arm)
        if any(p.requires_grad != active for p in params):
            raise RuntimeError(f"{name}: wrong gradient flag")
        deltas = [(p.detach().cpu() - before[names[id(p)]]).abs().max().item() for p in params]
        exact = all(torch.equal(p.detach().cpu(), before[names[id(p)]]) for p in params)
        if not all(torch.isfinite(p).all().item() for p in params):
            raise RuntimeError(f"{name}: nonfinite parameters")
        if not active and not exact:
            raise RuntimeError(f"{name}: frozen parameters changed")
        if active and require_change and exact:
            raise RuntimeError(f"{name}: no trainable parameters changed")
        report[name] = {
            "trainable": active, "count": sum(p.numel() for p in params),
            "unchanged": exact, "max_abs_change": max(deltas),
        }
    for name, p in model.named_parameters():
        if id(p) not in used and (p.requires_grad or not torch.equal(p.detach().cpu(), before[name])):
            raise RuntimeError(f"unused parameter changed or trainable: {name}")
    return report


def load_branch(model, pool, a):
    """Validate the source's recipe and load its stored weights before creating AdamW."""
    source = Path(a.branch_from)
    old = json.loads((source.parent / "report.json").read_text())["args"]
    current = {k: str(v) for k, v in vars(a).items()}
    # The new branch options, output location, device and schedule are the only differences.
    ignored = {"out", "device", "steps", "every", "branch_from", "freeze_part", "branch_step"}
    differences = {k: (old.get(k), v) for k, v in current.items()
                   if k not in ignored and old.get(k) != v}
    if differences:
        raise ValueError(f"source and branch training settings differ: {differences}")
    if source.name != f"model_{a.branch_step:05d}.pt":
        raise ValueError("source filename must name the branch step")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state.get("step") != a.branch_step:
        raise ValueError("source checkpoint step does not match --branch-step")
    model.load_state_dict(state["model"], strict=True)
    pool.load_state_dict(state["pool"], strict=True)
    configure(model, a.freeze_part)
    before = snapshot(model)
    meta = {
        "arm": a.freeze_part, "seed": a.seed, "start_step": a.branch_step,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "fresh_optimizer": True,
        "start_groups": audit(model, before, a.freeze_part, False),
    }
    print("branch " + json.dumps(meta, sort_keys=True), flush=True)
    return before, meta
