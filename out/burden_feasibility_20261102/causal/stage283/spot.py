"""Stage 283 (rules in causal/stage283/NOTES.md): a second soft spot for the synthetic main bank's renderer.

The main bank's latents hold two columns (z_content[3] and [4]) that the SCM draws for every subject, independent
of everything else, and that the renderer never uses when the lesion's amount is the factor. Column 3 becomes an
eighth factor, "spot": a second lesion, one sphere with the lesion's own one-voxel partial-volume edge and the
lesion's own two intensities, at a second fixed place in the white matter. Its volume is linear in tanh(gain * z),
as the lesion's is in tanh(burden):

    radius = full_radius * ((tanh(gain * z) + 1) / 2) ** (1/3)

``gain`` is the dose: it sets how much the sphere changes when the factor moves and leaves its place and full size
alone. The centre is the voxel nearest CENTRE at which a full-size sphere, edge included, lies in the white matter
and clear of the lesion's full-size support, so it never depends on either factor's value. A subject with no such
voxel raises SpotPlacementError: it is never redrawn, because a redraw would change its latents. (Only the image
effect's measurement asks for no_room="redraw": there a moved factor can leave no room, and stage 278's effect.py
already drops a subject whose move makes the generator redraw it.)

Nothing else is touched: the anatomy, the lesion and every latent are the main bank's, so no subject can be redrawn.
The spot is added where the views are rendered, not to the lesion load the renderer returns, so the bank's lesion
records (cells, vox) stay the lesion's alone. The two constants that normalise every scan (the dataset's fixed
reference, from its first 64 subjects) are computed with the spot switched off, so they are the main bank's and
every voxel outside the spot is the main bank's voxel. No tracked generator code changes: install() wraps one
renderer and configure() points bank.py at it.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D), str(HERE.parents[3])]  # bank.py; the repository root, for training.*
import bank as B  # noqa: E402
from eval.synthetic.synthetic_dataset import LesionPlacementError  # noqa: E402

SET_POSITION = B.set_position  # bank.py's own, kept so configure() never wraps twice
MAKE_DATASET = B.T.make_dataset  # training.main_conv_synthetic's, the one bank.chunk and effect.py call
FACTORS7 = dict(B.CAUSAL_FACTORS)
DIM, NAME = 3, "spot"  # z_content's first unused column
FACTORS8 = {d: (NAME if d == DIM else FACTORS7[d]) for d in sorted([*FACTORS7, DIM])}  # z_content's order
CENTRE = B.SECTION_CENTRES[2]  # (40, 32, 37): stage 87's section centre across the midline from the lesion's place


class SpotPlacementError(RuntimeError):
    """No room for the second spot. Not the renderer's LesionPlacementError: the subject must not be redrawn."""


def admissible(white, spacing, reach):
    """Voxels (full-volume indices) at which a sphere of support ``reach`` lies in the white matter ``white``: the
    renderer's own rule in _burden_in_white_matter, in bank.fixed_quantiles' order."""
    positions = np.argwhere(white)
    if not len(positions):
        return np.zeros((0, 3), dtype=np.int64)
    lower, upper = positions.min(0), positions.max(0) + 1
    box = white[tuple(slice(int(a), int(c)) for a, c in zip(lower, upper))]
    ok = distance_transform_edt(np.pad(box, 1), sampling=spacing)[1:-1, 1:-1, 1:-1] > reach + 1e-7
    return np.argwhere(ok) + lower


def nearest(cells, target):
    return cells[np.argmin(np.linalg.norm(cells - np.asarray(target), axis=1))]


def place(white, spacing, lesion_radius, radius, centre=CENTRE):
    """(the lesion's voxel as bank.set_position's 'fixed' rule puts it, the spot's voxel)."""
    lesion_reach, reach = lesion_radius + spacing / 2, radius + spacing / 2
    lesion_cells = admissible(white, spacing, lesion_reach)
    if not len(lesion_cells):
        raise SpotPlacementError("no admissible voxel for the lesion itself")
    lesion = nearest(lesion_cells, B.FIXED_CENTRE)
    cells = admissible(white, spacing, reach)
    clear = np.linalg.norm(cells - lesion, axis=1) * spacing >= lesion_reach + reach
    if not clear.any():
        raise SpotPlacementError(f"no voxel holds a spot of radius {radius:g} clear of the lesion")
    return lesion, nearest(cells[clear], centre)


def spot_load(renderer, tissue_map, latent, gain, radius, centre=CENTRE):
    """The spot's partial-volume load (the renderer's grid, values in [0, 1]) and its centre voxel."""
    spacing = 2.0 / (renderer.res - 1)
    white = tissue_map.detach().cpu().numpy() == 2
    _, voxel = place(white, spacing, renderer.lesion_radius, radius, centre)
    fraction = (float(np.tanh(gain * float(latent))) + 1.0) / 2.0
    r = radius * fraction ** (1.0 / 3.0)
    fade = min(1.0, 2.0 * r / spacing)
    middle = renderer.coords[tuple(int(i) for i in voxel)]
    ramp = ((r - torch.norm(renderer.coords - middle, dim=-1)) / spacing + 0.5).clamp(0.0, 1.0)
    load = fade * ramp
    if bool(((load > 0) & (tissue_map.to(load.device) != 2)).any()):
        raise RuntimeError("the second spot left the white matter; refusing to truncate it")
    return load, voxel


def install(renderer, gain, radius, centre=CENTRE, dim=DIM, no_room="error"):
    """Draw the spot on one renderer. Its state (the last anatomy's spot load and voxel) is renderer._spot283."""
    if no_room not in ("error", "redraw"):
        raise ValueError(f"no_room must be error or redraw, got {no_room!r}")
    if getattr(renderer, "_spot283", None) is not None:
        raise RuntimeError("this renderer already draws the second spot")
    real_structure, real_modality = renderer.render_structure, renderer.render_modality
    state = {"tissue": None, "load": None, "voxel": None, "off": False}

    def structure(z_content, *a, **k):
        tissue_map, lesion_load = real_structure(z_content, *a, **k)
        try:
            load, voxel = spot_load(renderer, tissue_map, z_content[dim], gain, radius, centre)
        except SpotPlacementError as error:
            if no_room == "redraw":
                raise LesionPlacementError(str(error)) from error
            raise
        if bool(((load > 0) & (lesion_load.to(load.device) > 0)).any()):
            raise RuntimeError("the second spot overlaps the lesion")
        state.update(tissue=tissue_map, load=load, voxel=voxel)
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
    """Point bank.py at this bank: the spot on every renderer bank.set_position touches (bank.chunk and stage 278's
    effect.py both call it) and "spot" among bank.CAUSAL_FACTORS (the bundle and the own parts read the names there).
    ``spot``: {"gain": g, "radius": r}, or None for the main bank. Idempotent, from bank.py's originals."""
    if spot is None:
        B.set_position, B.CAUSAL_FACTORS, B.T.make_dataset = SET_POSITION, dict(FACTORS7), MAKE_DATASET
        return

    def set_position(renderer, position):
        SET_POSITION(renderer, position)
        install(renderer, float(spot["gain"]), float(spot["radius"]), no_room=spot.get("no_room", "error"))

    def make_dataset(*a, **k):
        ds = MAKE_DATASET(*a, **k)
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
