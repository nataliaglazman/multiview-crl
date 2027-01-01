"""Seconds a fit takes at the real size (made-up numbers): 785 people fitted, 197 held, 512 numbers a scan, 253 measures."""
import time
import numpy as np
import ways386 as W
r = np.random.default_rng(0)
t = r.standard_normal((982, 60)); a, b = (t @ r.standard_normal((60, 512)) + 3 * r.standard_normal((982, 512)) for _ in "ab"); y = t @ r.standard_normal((60, 253)) + 5 * r.standard_normal((982, 253))
for w in W.WAYS:
    t0 = time.time(); W.predict(w, "side", a[:785], b[:785], a[785:], b[785:], y[:785]); print(w, f"{time.time() - t0:.1f} s", flush=True)
