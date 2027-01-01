"""Paths and predetermined inventory. No factor or label files."""
import hashlib
from pathlib import Path
import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
OLD = S.parent / "stage372"
TEST = np.linspace(0, 999, 128, dtype=int)
PC = [42, 2, 3, 4, 5]
A100 = list(range(6, 16))
NEW = ("plain", "plain_euc", "proj_pc", "proj_a100")
TARGETS = ("plain", "plain_euc", "tau1")
FAMILIES = {
    "plain": ("plain", A100, True), "plain_euc": ("plain_euc", A100, True),
    "proj_pc": ("codebatch_predict1_proj64", PC, False),
    "proj_a100": ("codebatch_predict1_proj64", PC, True),
    "recipe": ("codebatch_predict1", PC + A100, False),
    "aninfonce": ("codebatch_predict1_aninfonce", A100, True),
    "euc": ("codebatch_predict1_euc", A100, True),
    "e100": ("codebatch100_predict1", PC, False),
    "harm": ("codebatch_predict1_harm1", PC, False),
    "tau1": ("codebatch_predict1_tau1", PC, False)
}


def runs():
    for group, (tag, seeds, cluster) in FAMILIES.items():
        for seed in seeds:
            suffix = "_a100" if cluster or seed in A100 else ""
            if seed != 42:
                suffix += f"_s{seed}"
            path = D / "runs" / f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_{tag}_c8_20k{suffix}"
            yield group, seed, f"{group}_{seed}", path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
