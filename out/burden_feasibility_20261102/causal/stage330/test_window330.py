"""Stage 330: the windows against scans masked and cropped another way (S330_STANDIN, made-up scans), and refusals."""
import contextlib
import functools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage301"), str(HERE.parent / "stage190"), str(HERE.parents[1])]
import score190  # noqa: E402
import standin330  # noqa: E402
import warm  # noqa: E402
import window330 as W  # noqa: E402

ROOT = Path(os.environ["S330_STANDIN"])
FINE, COARSE, CUTS = ROOT / "bank_n4_192", ROOT / "bank_n4_96", ROOT / "boxes"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@functools.lru_cache(None)
def outline(count, region):
    """The region on the 1 mm grid from stage 190's to_1mm, and the first voxel of its window in a scan padded by the window's edge."""
    labels, edge = np.load(HERE / "maps330.npz")[W.MAPS[count][0]], W.WINDOW[count]
    mask = score190.to_1mm(np.where(labels == int(region[1:]), 0, 99), W.OFFSETS) == 0
    where = np.argwhere(mask) + edge
    low, high = where.min(0), where.max(0) + 1
    return mask, low - (edge - (high - low)) // 2


def another_way(arm, region, scan):
    """The window of one 1 mm scan from stage 190's code: the region's labels moved to 1 mm by to_1mm, the 2 mm detail by
    masked_block_means (adni_bank.py's block_mean), the window cut from the padded scan."""
    blur, count = W.ARMS[arm]
    (mask, start), edge, x = outline(count, region), W.WINDOW[count], np.asarray(scan)
    if blur:
        low = score190.masked_block_means(np.roll(x.astype(np.float32), tuple(-o for o in W.OFFSETS), axis=(0, 1, 2)))
        x = np.roll(score190.upsample(low), W.OFFSETS, axis=(0, 1, 2)).astype(np.float16)
    x = np.pad(np.where(mask, x, np.float16(0)), edge)
    return x[tuple(slice(a, a + edge) for a in start)].astype(np.float32)


class Windows(unittest.TestCase):
    def one(self, arm, region):
        bank = W.window_bank(warm.Bank, CUTS, arm, region)
        for split in ("train", "val", "test"):
            ours = bank(FINE, split, "t1", None, False, real=True)
            whole = [np.load(FINE / f"{split}_{v}.npy", mmap_mode="r") for v in ("t1", "flair")]
            rows = np.array([5, 0, len(ours) - 1, 5])
            got = ours.images(rows, DEVICE)
            self.assertEqual((tuple(got.shape), got.dtype), ((8, 1, *(W.WINDOW[W.ARMS[arm][1]],) * 3), torch.float32))
            for k, (v, row) in enumerate((v, r) for v in range(2) for r in rows):
                want = another_way(arm, region, whole[v][row])
                self.assertTrue(np.array_equal(got[k, 0].cpu().numpy(), want), (arm, region, split, k))
                self.assertGreater(np.abs(want).max(), 0)

    def test_f16(self):
        self.one("F16", "g05")

    def test_f64(self):
        self.one("F64", "g12")

    def test_b16(self):
        self.one("B16", "g11")

    def test_b64(self):
        self.one("B64", "g60")

    def test_blurring_takes_the_fine_detail_and_nothing_else(self):
        """What blurring removes averages out in every whole block, so it is uncorrelated with what stays: r(scan, blurred)
        is the ratio of their spreads. The brain's outline stays, but for blocks under half brain."""
        rows = np.arange(6)
        f, b = (W.window_bank(warm.Bank, CUTS, arm, "g12")(FINE, "val", "t1", None, False, real=True).images(rows, "cpu").numpy() for arm in ("F64", "B64"))
        brain = f != 0
        self.assertGreater((b[~brain] == 0).mean(), 0.99)
        ratio = b[brain].std() / f[brain].std()
        self.assertAlmostEqual(np.corrcoef(f[brain], b[brain])[0, 1], ratio, 2)
        self.assertLess(ratio, 0.9)

    def test_a_smaller_n_reads_the_first_people(self):
        bank = W.window_bank(warm.Bank, CUTS, "F64", "g12")
        few, everyone = bank(FINE, "train", "t1", 34, False, real=True), bank(FINE, "train", "t1", None, False, real=True)
        self.assertEqual((len(few), len(everyone)), (34, 72))
        self.assertTrue(torch.equal(few.images(np.arange(34), "cpu"), everyone.images(np.arange(34), "cpu")))


class Regions(unittest.TestCase):
    def test_both_maps_cover_the_same_brain_once_and_fit_their_windows(self):
        cover = []
        for count in W.MAPS:
            masks = [W.region_mask(count, f"g{i:02d}") for i in range(count)]
            total = sum(fine.astype(np.uint8) for _, fine in masks)
            self.assertEqual(total.max(), 1)
            cover.append(total == 1)
            for i, (coarse, fine) in enumerate(masks):
                self.assertEqual(int(fine.sum()), 8 * int(coarse.sum()))
                self.assertLessEqual(max(s.stop - s.start for s in W.box_of(fine)), W.WINDOW[count] - 6 if count == 16 else W.WINDOW[count] - 10, i)
        self.assertTrue(np.array_equal(*cover))

    def test_offsets_are_stage_190s(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, meta in json.loads((HERE / "bank_grids.json").read_text()).items():
                Path(tmp, name).mkdir()
                Path(tmp, name, "bank_meta.json").write_text(json.dumps(meta))
            self.assertEqual(score190.grid_offsets(f"{tmp}/bank_n4_192", f"{tmp}/bank_n4_96"), W.OFFSETS)

    def test_regions_would_not_wrap(self):
        edge = np.zeros((96,) * 3, bool)
        edge[0, 40, 40] = True
        with self.assertRaises(SystemExit):
            W.to_1mm(edge)


class Gates(unittest.TestCase):
    def test_gate_m(self):
        for arm in ("F64", "B64"):
            bank = W.window_bank(warm.Bank, CUTS, arm, "g12")
            people, lowest, empty = W.check(bank, FINE, COARSE, "t1", DEVICE)
            self.assertEqual((people, empty), (16, 0))
            self.assertGreater(lowest, 0.99)
            for change in ("a voxel", "outside", "people"):
                wrong = W.window_bank(warm.Bank, CUTS, arm, "g12")
                boxes = wrong(FINE, "val", "t1", None, False, real=True).boxes(DEVICE)
                inside = torch.as_tensor(wrong.mask[wrong.box])
                if change == "people":
                    boxes[1][:] = boxes[1].roll(1, 0)
                else:
                    at = tuple(torch.argwhere(inside if change == "a voxel" else ~inside)[0])
                    boxes[1][0][at] += 1
                with self.assertRaisesRegex(SystemExit, "gate M fails on val flair"):
                    W.check(wrong, FINE, COARSE, "t1", DEVICE)

    def test_gate_m_and_scans_without_the_region(self):
        """One person whose T1 holds no brain in the region is let through and counted; a region empty in most is refused."""
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, mock.patch.object(sys, "argv", ["", tmp, "2", "2", "2"]):
            standin330.main()
            fine, coarse, (small, large) = Path(tmp, "bank_n4_192"), Path(tmp, "bank_n4_96"), W.region_mask(64, "g12")
            for many in (False, True):
                for split in ("train", "val") if many else ("val",):
                    for view in ("t1", "flair") if many else ("t1",):
                        for root, mask in ((fine, large), (coarse, small)):
                            x = np.load(root / f"{split}_{view}.npy", mmap_mode="r+")
                            for i in range(2) if many else (1,):
                                x[i][mask] = 0
                            x.flush()
                cuts = Path(tmp, f"boxes{many}")
                with contextlib.redirect_stdout(None):
                    for split in ("train", "val"):
                        for view in ("t1", "flair"):
                            W.cut(cuts, fine, split, view)
                bank = W.window_bank(warm.Bank, cuts, "B64", "g12")
                if many:
                    with mock.patch.object(W, "FEW", 2), self.assertRaisesRegex(SystemExit, "8 of 8 scans hold no brain"):
                        W.check(bank, fine, coarse, "t1", DEVICE)
                else:
                    people, lowest, empty = W.check(bank, fine, coarse, "t1", DEVICE)
                    self.assertEqual((people, empty), (4, 1))
                    self.assertGreater(lowest, 0.99)

    def test_gate_m_sees_a_grid_one_voxel_off(self):
        """The regions one 1 mm voxel off (the banks' offset left out): the windows still hold the scan, but another tissue."""
        real, W.OFFSETS = W.OFFSETS, (0, 0, 0)
        try:
            bank = W.window_bank(warm.Bank, CUTS, "F64", "g12")

            class Direct(bank):  # the window cut from the scans with the wrong offset, so only the 2 mm comparison can see it
                def boxes(self, device):
                    return [torch.from_numpy(np.where(bank.mask[bank.box], np.stack([s[bank.box] for s in v]), np.float16(0))).to(device) for v in (self.t1, self.flair)]

            with self.assertRaisesRegex(SystemExit, "other tissue"):
                W.check(Direct, FINE, COARSE, "t1", DEVICE)
        finally:
            W.OFFSETS = real

    def test_refusals(self):
        for bad in ("g16", "all", "6"):
            with self.assertRaisesRegex(SystemExit, "is not one of"):
                W.region_mask(16, bad)
        with self.assertRaisesRegex(SystemExit, "is not one of"):
            W.replace(warm, CUTS, "F32", "g00")
        with self.assertRaisesRegex(SystemExit, "reads the scan alone"):
            W.window_bank(warm.Bank, CUTS, "F64", "g12")(FINE, "val", "t1", None, True, real=True)
        for run in ("x_F64_g13_s42", "x_B64_g12_s42", "x_F16_g12_s42"):
            with self.assertRaisesRegex(SystemExit, "is not named for"):
                W.train("F64", "g12", CUTS, COARSE, [str(FINE), run, "cold", "1", "1", "--t1key", "t1"])
        with tempfile.TemporaryDirectory() as tmp:  # a cut of another region, or an unfinished one
            for name in ("t1", "flair"):
                Path(tmp, f"GEO64_g12_val_{name}.npy").symlink_to(CUTS / f"GEO64_g13_val_{name}.npy")
            with self.assertRaisesRegex(SystemExit, "the cut of g12 val t1 is"):
                W.window_bank(warm.Bank, tmp, "F64", "g12")(FINE, "val", "t1", None, False, real=True).boxes("cpu")

    def test_the_network_is_built_for_the_window(self):
        seen = []
        fake = SimpleNamespace(Bank=warm.Bank, ae_arm=lambda model, seed, channels, edge, units: seen.append((seed, channels, edge, units)))
        W.replace(fake, CUTS, "B64", "g12")
        fake.ae_arm(None, 7, 2, 192, 32)
        W.replace(fake2 := SimpleNamespace(Bank=warm.Bank, ae_arm=lambda *a: seen.append(a[1:])), CUTS, "F16", "g05")
        fake2.ae_arm(None, 7, 2, 192, 32)
        self.assertEqual(seen, [(7, 2, 64, 32), (7, 2, 96, 32)])


if __name__ == "__main__":
    unittest.main()
