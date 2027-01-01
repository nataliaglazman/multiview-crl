# Stage 400: our region networks read the way SimCLR is read

Rules: `rules_frozen.md` (2026-12-28 15:31:05 GMT rules_frozen.md sha256 3a3c03483ea644e5e7d599103b0cecc3308cf07e7fc8945f91feb2b386abd79e, before any code of this stage ran on ADNI).

- `export400.py` (GPU job), `read400.py` (CPU job), `recount400.py` (second count), `go400.sh` (watcher), `make_jobs400.py` (writes the job scripts from stage 384's).
- Tests on made-up data, all pass: `test_export.txt`, `trial.txt` (whole reading job; spoilt inputs stop it), `test_words400.py`. Work folder `/data/natalia/stage400_trial/`.

## Result (28 Dec 2026, 15:41 GMT; GPU 5.5 minutes, CPU 3.5): GAINS, but only just; question 2 can't tell

`back/rule.txt`, `back/result.json`, `back/draws.npz` (group results). All gates pass; stage 384's four numbers come out exactly; `recount400.py` agrees (1e-15, `recount.txt`).

- **Question 1:** 4 mm averages .351 against the last layer's .331: +.0202 [+.011, +.028], line .02. Copies: +.022, +.019, +.020. Trained minus untrained at 4 mm +.056 [+.044, +.069].
- **The gain is not made by training.** Untrained networks gain more from this way of reading (.247 to .295, +.048 [+.036, +.057]); training adds .084 [.074, .095] at the last layer and .056 at 4 mm. The rule asked only that trained reads more than untrained at that layer.
- **Question 2:** share .51 [.34, .67]: untrained last layer .247, our 256 largest pieces .283, SimCLR's random twin .319.
- Described: 8 mm layer .361 (+.030 [+.021, +.039] over the last layer; twice the 4 mm layer's numbers). SimCLR .409. 4 mm cut to 512 .320 alone; beside the codes .342, +.020 [+.008, +.033] over two copies of the codes, .035 [.022, .049] below codes + SimCLR.
- Autoencoder minus contrastive, seed 42: last layer -.046, 4 mm -.052, 8 mm -.062, all intervals below 0.
- Groups: thickness +.035 [+.021, +.050] gains most; hippocampus, ventricles, lesion load and the medial temporal own parts show no clear gain.

**Limits.** The ridge penalty sits at the smallest value of its grid in 12% of the fits of the contrastive last layer (37% untrained, 20% SimCLR), under 1% at 4 mm: a wider grid could lift the last layer a little, and the pass is by .0002. Not tested. The curved step sits at its largest penalty in most fits, so these are nearly straight-line readings. Three copies are few. These 272 people have judged many stages.

Nothing further was run. The bias test and more autoencoder copies need a new yes from Natalia.

**Correction (28 Dec, after the result; no number changes).** The "untrained" region networks here (and in stages 330 and 384) are random networks of the same shape, not the exact starts of the trained runs: the trainer draws a two-channel first layer at the seed and cuts one channel (`--cut-residual`), while the saved step-0 codes come from a one-channel draw. Seen in the code, not tested on weights.

**Contrastive minus autoencoder, seed 42, from the saved draws (seen after the result, one autoencoder copy):** codes +.020 [.010, .032], last layer +.046 [.037, .056], 4 mm +.052 [.044, .061], 8 mm +.062 [.046, .083]; change from codes to 8 mm +.043 [.028, .060], in the cortex (thickness +.066, area +.058), not in the medial temporal measures (+.010).
