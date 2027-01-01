import ctypes
from pathlib import Path
import numpy as np
from scipy.stats import norm
lib = ctypes.CDLL(str(Path(__file__).with_name("libpcfast.so")))
def bits(corr, n, alpha=0.05):
    c = np.ascontiguousarray(corr, dtype=np.float64); shape, p = c.shape[:-2], c.shape[-1]
    c = c.reshape(-1, p, p); out = np.empty((len(c), p), dtype=np.uint32)
    lib.skeletons(c.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(len(c)), ctypes.c_int(p), ctypes.c_int(int(n)), ctypes.c_double(norm.isf(alpha / 2)), out.ctypes.data_as(ctypes.c_void_p))
    return out.reshape(*shape, p)
def skeletons(corr, n, alpha=0.05):
    b = bits(corr, n, alpha); p = b.shape[-1]
    return (b[..., None] >> np.arange(p) & 1).astype(bool)
