"""Stage 212's 256 boxes on the 1 mm grid, by stage 406's own function; no person's data.   python boxes421.py PARCELS212 OUT"""
import sys

import numpy as np

import export406 as E

small = np.load(sys.argv[1])["GEO256"]
big = E.boxes_1mm(small)
assert big.shape == (192,) * 3 and set(np.unique(big)) == set(range(-1, 256))
np.savez_compressed(sys.argv[2], GEO256=big.astype(np.int16))
size = np.bincount(big[big >= 0])
at = np.array([np.ptp(np.argwhere(big == b), axis=0) + 1 for b in range(256)])
print("boxes", len(size), "voxels of 1 mm a box: median", int(np.median(size)), "smallest", size.min(), "largest", size.max(), "; extent along the three axes in mm, median", np.median(at, 0), "smallest extent, 5th percentile", np.percentile(at.min(1), 5),
      "; cube of the median volume has an edge of", round(float(np.median(size)) ** (1 / 3), 1), "mm")
