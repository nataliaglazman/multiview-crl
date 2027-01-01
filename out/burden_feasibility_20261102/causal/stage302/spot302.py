"""Stage 302 (rules in causal/stage302/NOTES.md): a faint spot that is linked into the graph and sits at one place.

Stage 283's spot.py draws a second small sphere whose volume is linear in tanh(gain * latent), at the admissible
white-matter voxel nearest a target. This module reuses its placement and its sphere (spot.place, spot.spot_load)
and changes three things, all fixed by the rules before any bank existed:

  - the latent is the spot's VALUE, 0.6 * brain + 0.8 * (free latent column 3): brain -> spot is a new edge of the
    graph, the value has unit variance, and column 3 is the spot's own part (its own noise);
  - the full radius is 0.06 (stage 283: 0.09);
  - the target voxel is (35, 38, 38) (stage 283: (40, 32, 37)): the one place where every one of the main bank's
    3,400 subjects has room within a voxel (site302_search.py, site302_place.py).

Nothing else is touched: the anatomy, the lesion, every stored latent and every random draw are the main bank's.
The stored latent columns stay the main bank's too (column 3 is the own part); the spot's value is computed from
them by value(). The renderer state lives in renderer._spot283, the attribute stage 283's helpers look for.
"""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage283"))
import spot as S  # noqa: E402  (stage 283; it puts the stage root and the repository root on the path)
from eval.synthetic.synthetic_dataset import LesionPlacementError  # noqa: E402

B = S.B
RADIUS = 0.06
CENTRE = (35, 38, 38)
PLACES = ((35, 38, 38), (35, 38, 39), (35, 39, 39))  # where the spot's centre lands, over all 3,400 subjects
LINK = 0.6
OWN = float(np.sqrt(1.0 - LINK**2))  # 0.8
PARENT, DIM, NAME = 0, S.DIM, S.NAME  # brain's latent column; the spot's own-part column; "spot"
RUNGS = {"a": 0.40, "b": 0.25}
CUBE = ((27, 43), (30, 46), (30, 46))  # the region: inclusive voxel ranges, 17 a side
CROP = ((30, 40), (33, 43), (33, 43))  # the small crop of the addition: 11 a side
FACTORS8 = dict(S.FACTORS8)


def value(zc):
    """The spot's value from the stored latent columns (any leading shape): LINK * brain + OWN * own part."""
    zc = np.asarray(zc, dtype=np.float64)
    return LINK * zc[..., PARENT] + OWN * zc[..., DIM]


def box_mask(box, shape=(64, 64, 64)):
    mask = np.zeros(shape, dtype=bool)
    mask[tuple(slice(lo, hi + 1) for lo, hi in box)] = True
    return mask


def install(renderer, gain, radius=RADIUS, centre=CENTRE, no_room="error"):
    """Draw the linked spot on one renderer (stage 283's install with the value in place of column 3)."""
    if no_room not in ("error", "redraw"):
        raise ValueError(f"no_room must be error or redraw, got {no_room!r}")
    if getattr(renderer, "_spot283", None) is not None:
        raise RuntimeError("this renderer already draws a second spot")
    real_structure, real_modality = renderer.render_structure, renderer.render_modality
    state = {"tissue": None, "load": None, "voxel": None, "off": False, "value": None}

    def structure(z_content, *a, **k):
        tissue_map, lesion_load = real_structure(z_content, *a, **k)
        latent = LINK * float(z_content[PARENT]) + OWN * float(z_content[DIM])
        try:
            load, voxel = S.spot_load(renderer, tissue_map, latent, gain, radius, centre)
        except S.SpotPlacementError as error:
            if no_room == "redraw":
                raise LesionPlacementError(str(error)) from error
            raise
        if bool(((load > 0) & (lesion_load.to(load.device) > 0)).any()):
            raise RuntimeError("the second spot overlaps the lesion")
        state.update(tissue=tissue_map, load=load, voxel=voxel, value=latent)
        return tissue_map, lesion_load

    def modality(tissue_map, lesion_load, *a, **k):
        kept = state["tissue"]
        if kept is None or kept.shape != tissue_map.shape or not torch.equal(kept.to(tissue_map.device), tissue_map):
            raise RuntimeError("the second spot was drawn for another anatomy than the one being rendered")
        if state["off"]:  # the fixed reference is being computed: the main bank's own scans
            return real_modality(tissue_map, lesion_load, *a, **k)
        load = state["load"].to(lesion_load.device, lesion_load.dtype)
        return real_modality(tissue_map, (lesion_load + load).clamp(0.0, 1.0), *a, **k)

    renderer.render_structure, renderer.render_modality = structure, modality
    renderer._spot283 = state
    return state


def configure(spot):
    """Point bank.py at this stage's bank, as stage 283's spot.configure does for its own: the linked spot on every
    renderer bank.set_position touches, "spot" among bank.CAUSAL_FACTORS, and the fixed reference computed with the
    spot off. ``spot``: {"gain": g} (optionally "radius", "centre", "no_room"), or None for the main bank."""
    if spot is None:
        S.configure(None)
        return

    def set_position(renderer, position):
        S.SET_POSITION(renderer, position)
        install(renderer, float(spot["gain"]), float(spot.get("radius", RADIUS)),
                tuple(spot.get("centre", CENTRE)), spot.get("no_room", "error"))

    def make_dataset(*a, **k):
        ds = S.MAKE_DATASET(*a, **k)
        real = ds._compute_fixed_reference

        def compute(*args, **kwargs):
            state = getattr(ds._inner.renderer, "_spot283", None)
            if state is None:
                raise RuntimeError("the fixed reference was asked for before the spot was put on this renderer")
            state["off"] = True
            try:
                return real(*args, **kwargs)
            finally:
                state["off"] = False

        ds._compute_fixed_reference = compute
        return ds

    B.set_position, B.CAUSAL_FACTORS, B.T.make_dataset = set_position, dict(FACTORS8), make_dataset
