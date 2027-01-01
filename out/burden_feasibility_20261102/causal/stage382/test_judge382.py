"""Stage 382: the words, case by case, on made-up numbers.   PYTHONPATH=stage364:stage355 python test_judge382.py"""
import numpy as np

import score382 as S

r = np.random.default_rng(0)
noise = r.standard_normal((1, 1000))
noise = (noise - noise.mean()) / noise.std(ddof=1)
reads = lambda v, sd: np.concatenate([np.array(v, float)[:, None], np.array(v, float)[:, None] + sd * noise], axis=1)
word = lambda a, b, sd=.03: S.judge(reads(a, sd), reads(b, 0), 431, S.WORDS["swap - con"])["word"]
for a, b, sd, want in (([.5, .54, .52], [.3, .3, .3], .03, "the swap helps"), ([.3, .3, .3], [.5, .54, .52], .03, "the swap hurts"), ([.32, .31, .33], [.3] * 3, .01, "no difference that counts"),
                       ([.39] * 3, [.3] * 3, .01, "cannot tell"), ([.9, .9, .29], [.3] * 3, .03, "cannot tell"), ([.45, .45, .45], [.3] * 3, .1, "cannot tell"), ([.401, .401, .401], [.3] * 3, .01, "the swap helps")):
    assert word(a, b, sd) == want, (a, b, want, word(a, b, sd))
# the same gap and interval as stage 364's own function
import score364
a, b = reads([.5, .54, .52], .03), reads([.3, .31, .2], .01)
x, y = S.judge(a, b, 431, S.WORDS["con - ae"]), score364.judge(a, b, [0, 0])
assert all(x[k] == y[k] for k in ("gap", "low", "high", "each", "se_people", "se_seeds", "df", "word"))
assert [S.run_name(t) for t in ("con_32_s1", "swap_32_s2")] == ["adni_n4_96_spots32_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s1", "adni_n4_96_spots32_cubeswap_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s2"]
print("JUDGE TEST PASSES")
