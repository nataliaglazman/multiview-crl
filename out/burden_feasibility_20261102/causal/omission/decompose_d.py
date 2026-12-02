"""Post hoc (after the 25 Nov reading): what share of the omitted signal D's variance is style, and what share shared
content? R2 of D (pooled over its dimensions) from 5-fold ridge on each block; content with squares and products."""
import glob
import sys

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def share(x, d):
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))
    pred = cross_val_predict(pipe, x, d, cv=KFold(5, shuffle=True, random_state=0))
    return 1 - ((d - pred) ** 2).sum() / ((d - d.mean(0)) ** 2).sum()


poly = lambda x: PolynomialFeatures(2, include_bias=False).fit_transform(StandardScaler().fit_transform(x))
for f in sorted(glob.glob(sys.argv[1] + "/d_*.npz")):
    a = np.load(f)
    content = np.column_stack([a["zc"], a["centre"]])
    blocks = {"source style": poly(a["style_src"]), "other style": poly(a["style_dst"]),
              "content (7 factors + lesion centre)": poly(content),
              "content + source style": np.column_stack([poly(content), poly(a["style_src"])])}
    name = f.split("/d_")[1].replace("ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_", "")
    print(f"{name[:-4]:40s} " + "  ".join(f"{k} {share(x, a['d']):.2f}" for k, x in blocks.items()))
