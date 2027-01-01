"""both2_418.line, by itself: ridge from products, strength by leave-one-out."""
import numpy as np

STEPS = np.logspace(-5, 2, 15)


def line(k, y):
    """Ridge from products: k (everyone, everyone), y (training people, numbers). Everyone's guesses, the leave-one-out share, the step."""
    n, my = len(y), y.mean(0)
    lam, u = np.linalg.eigh(k[:n, :n])
    lam, uy = np.maximum(lam, 0), u.T @ (y - my)
    share = []
    for a in STEPS * lam[-1]:
        h = lam / (lam + a)
        e = (y - my - u @ (h[:, None] * uy)) / (1 - (u**2) @ h - 1 / n)[:, None]
        share.append(1 - float((e**2).sum() / ((y - my) ** 2).sum()))
    i = int(np.argmax(share))
    return k[:, :n] @ (u @ (uy / (lam + STEPS[i] * lam[-1])[:, None])) + my, share[i], i
