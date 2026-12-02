"""bank.py --lesion-position sections (stage 87): the drawn voxel, the section and the placement, on synthetic masks.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import bank

RES = 64
SPACING = 2.0 / (RES - 1)
REACH = 0.1 + SPACING / 2


def white_matter():
    """An ellipsoid of white matter filling most of the 64^3 grid."""
    idx = np.stack(np.meshgrid(*[np.arange(RES)] * 3, indexing="ij"), -1)
    return (((idx - 31.5) / np.array([24, 18, 16])) ** 2).sum(-1) <= 1


def admissible_voxels(white):
    positions = np.argwhere(white)
    lower, upper = positions.min(0), positions.max(0) + 1
    box = white[tuple(slice(int(a), int(c)) for a, c in zip(lower, upper))]
    ok = distance_transform_edt(np.pad(box, 1), sampling=SPACING)[1:-1, 1:-1, 1:-1] > REACH + 1e-7
    return np.argwhere(ok) + lower


class BankSectionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.white = white_matter()
        cls.cells = admissible_voxels(cls.white)

    def test_drawn_voxel_inverts_the_fixed_placement(self):
        for target in [(20, 30, 31), (45, 25, 36), *bank.SECTION_CENTRES]:
            q = bank.fixed_quantiles(self.white, SPACING, REACH, target)[0]
            nearest = self.cells[np.argmin(np.linalg.norm(self.cells - np.asarray(target), axis=1))]
            np.testing.assert_array_equal(bank.drawn_voxel(self.white, SPACING, REACH, q), nearest)

    def test_drawn_voxel_is_admissible_for_any_draw(self):
        rng = np.random.default_rng(0)
        allowed = {tuple(c) for c in self.cells}
        for q in rng.random((50, 3)):
            self.assertIn(tuple(bank.drawn_voxel(self.white, SPACING, REACH, q)), allowed)

    def test_section_is_the_nearest_centre(self):
        for k, centre in enumerate(bank.SECTION_CENTRES):
            self.assertEqual(bank.section_of(centre), k)
            self.assertEqual(bank.section_of(np.asarray(centre) + 1), k)

    def test_set_position_places_at_the_drawn_sections_site(self):
        seen = []
        renderer = SimpleNamespace(lesion_count=1, res=RES, lesion_radius=0.1,
                                   _burden_in_white_matter=lambda tissue, burden, q: seen.append(q.numpy()))
        bank.set_position(renderer, "sections")
        tissue = torch.tensor(np.where(self.white, 2, 1))
        rng = np.random.default_rng(1)
        sections = []
        for drawn_q in rng.random((40, 3)):
            renderer._burden_in_white_matter(tissue, 0.0, torch.tensor(drawn_q[None], dtype=torch.float64))
            drawn = bank.drawn_voxel(self.white, SPACING, REACH, drawn_q)
            site = bank.SECTION_CENTRES[bank.section_of(drawn)]
            placed = bank.drawn_voxel(self.white, SPACING, REACH, seen[-1][0])
            nearest = self.cells[np.argmin(np.linalg.norm(self.cells - np.asarray(site), axis=1))]
            np.testing.assert_array_equal(placed, nearest)
            sections.append(bank.section_of(drawn))
        self.assertGreater(len(set(sections)), 1)

    def test_random_and_fixed_are_unchanged(self):
        renderer = SimpleNamespace(lesion_count=1, res=RES, lesion_radius=0.1, _burden_in_white_matter=None)
        bank.set_position(renderer, "random")
        self.assertIsNone(renderer._burden_in_white_matter)
        seen = []
        renderer._burden_in_white_matter = lambda tissue, burden, q: seen.append(q.numpy())
        bank.set_position(renderer, "fixed")
        renderer._burden_in_white_matter(torch.tensor(np.where(self.white, 2, 1)), 0.0,
                                         torch.tensor([[0.3, 0.6, 0.2]], dtype=torch.float64))
        np.testing.assert_allclose(seen[0], bank.fixed_quantiles(self.white, SPACING, REACH, bank.FIXED_CENTRE))


if __name__ == "__main__":
    unittest.main()
