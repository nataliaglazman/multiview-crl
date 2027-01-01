# Stage 405: a 12 x 12 x 12 x 8 last layer for the 1 mm whole-brain network, both models

Rules: RULES.md (frozen 28 Dec 2026, 15:47 GMT, before any code; `frozen.sha256`). Approved by Natalia on 28 Dec 2026, 15:37 GMT ("can we do all 3").

## Files

- `make_warm405.py` writes the trainer copy `warm.py` (stage 313's with `--fine-last`) and `export405.py`; `check_copy405.py` is gate G1 (`check_copy405.txt`, `check_copy405.log`).
- `make_jobs405.py` writes `job_train405.sh` (arm F contrastive, arm G autoencoder) and `job_read405.sh` (stage 384's reading job with `read405.py`).
- `go405.sh`: checks, copies, sends the two training jobs and then the reading job, each once; brings back group results to `back/`.

## Rehearsals on made-up data (28 Dec, lab PC)

- `check_copy405.py`: with the option off the copy trains as stage 313's to the last bit (R1's and P1's flags); with it on, a stopped run continues exactly; CHECK COPY 405 PASSES.
- `trial405.sh` (`trial405.log`): the training job for both arms on made-up scans, a second start changes nothing, the join refuses a run with another setting and an autoencoder that starts elsewhere: TRIAL 405 PASSES. (A first run failed only because its stand-in for R1 had been trained with an absolute folder name.)
- `trial405r.sh` (`trial405r.log`): the reading job on made-up people in stage 384's rehearsal folder; the words come out as the made-up codes were built (1 yes, 2 yes, 3 not yes).
- `tested.sha256`: the files as rehearsed.

## Results

To come.
