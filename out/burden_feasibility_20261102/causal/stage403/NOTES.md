# Stage 403: region codes of 64 numbers, both models

Rules: RULES.md (frozen 28 Dec 2026, 15:47 GMT, before any code; `frozen.sha256`). Approved by Natalia on 28 Dec 2026, 15:37 GMT ("can we do all 3").

## Files

- `make_jobs403.py` writes `curve403.py`, `job_c403.sh` (stage 330's job with 64 code numbers), `job_a403.sh` (stage 352's job with 64; it exports every kept step, so it needs no partner) and `job_read403.sh` (stage 384's reading job).
- `read403.py`: join (gate G1 and each region's codes at the contrastive stop), then stage 384's reader on C64, A64 beside the saved C32, A32.
- `go403.sh`: checks, copies, sends eight training jobs and then the reading job, each once; brings back group results to `back/`.

## Rehearsals on made-up data (28 Dec, lab PC)

- `mock403.sh` (`mock403.log`, `mock403_join.log`): both training jobs on made-up scans, two regions; a stopped contrastive job goes on after its last save; a third start changes nothing; seed 1 and arm F64 are refused; the join
  refuses a run with another setting and an autoencoder that starts elsewhere. First run found one fault in the join's summary (the "directions in use" are stored per scan type); fixed, the join run again: MOCK 403 PASSES.
- `trial403r.sh` (`trial403r.log`): the reading job on made-up people in stage 384's rehearsal folder. Gate G2 passes with distance 0. The words come out as the made-up codes were built: 1 yes, 2 yes, 3 no change worth having.
  (A first version of the made-up wide autoencoder code was twice as wide with fresh noise, which truly reads a little more; it was replaced by the narrow code beside a rotated copy of itself.)
- `tested.sha256`: the files as rehearsed.

## Results

To come.
