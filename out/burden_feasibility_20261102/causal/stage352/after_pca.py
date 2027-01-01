"""Stage 352, AFTER the result, no rule rests on it: do the 8 best linear numbers of the cube (what squared error rewards most) hold the spot? Training people fit, test people read; linear."""
import numpy as np
import incube352 as I

z = {s: np.load(I.BANK / f"{s}_zc.npy").astype(float) for s in ("train", "test")}
print("latent columns", z["train"].shape)
for view in I.VIEWS:
    a, b = I.cube("train", view), I.cube("test", view)
    m = a.mean(0)
    w, v = np.linalg.eigh(np.cov((a - m).T))
    v = v[:, ::-1]
    for k in (8, 16, 32, 64, 128, 256):
        A = np.c_[np.ones(len(a)), (a - m) @ v[:, :k]]
        B = np.c_[np.ones(len(b)), (b - m) @ v[:, :k]]
        r = []
        for j in range(z["train"].shape[1]):
            o = [i for i in range(z["train"].shape[1]) if i != j]
            Z, Y = np.c_[np.ones(len(a)), z["train"][:, o]], np.c_[np.ones(len(b)), z["test"][:, o]]
            c = np.linalg.lstsq(Z, z["train"][:, j], rcond=None)[0]
            t, u = z["train"][:, j] - Z @ c, z["test"][:, j] - Y @ c
            if t.std() < 1e-9:
                r.append(np.nan); continue
            r.append(1 - ((u - B @ np.linalg.lstsq(A, t, rcond=None)[0]) ** 2).mean() / u.var())
        print(view, k, "components:", " ".join(f"{x:.2f}" for x in r))
