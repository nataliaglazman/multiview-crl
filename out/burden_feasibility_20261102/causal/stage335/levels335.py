"""Stage 335: the hidden features, their columns of the true values and the one level at which everyone is drawn (NOTES.md)."""

HIDDEN = {"ventricle": [1, -1.0], "burden": [2, 0.0], "thickness": [5, 0.0], "temporal": [6, 0.0], "lr": [7, 0.0], "sulcal": [8, 0.0]}
LEVELS = [tuple(v) for v in HIDDEN.values()]
