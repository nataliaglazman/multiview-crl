# Stage 404: notes

Rules: RULES.md (frozen 28 Dec 2026, 15:47 GMT, before any code). Approved by Natalia on 28 Dec 2026, 15:37 GMT ("can we do all 3"): four tuning runs and at most three final runs, each once, at most 16 GPU hours, and the CPU jobs that choose and read.

## What was checked before any job was sent (28 Dec 2026, made-up data only)

- `check_copy404.py` (log: check_copy404.log, result: check_copy404.txt): with the new options left out, the trainer copy `warm.py` gives stage 353's weights to the last bit; each set-up changes the weights and writes its own line in the log. CHECK COPY 404 PASSES.
- `mock404.sh` (log: mock404.log): the four tuning runs, a run stopped and continued (same weights to the last bit), the choice, one final run, a second start (changes nothing) and every refusal. MOCK 404 PASSES.
- `trial404r.sh` (log: trial404r.log): the reading job on made-up codes with the answer built in; it says TUNING HELPS, as built.
- The code copy used for the mock came from the cluster (code files only) into /data/natalia/stage404_trial/code.

## A weak spot of the rehearsal, and why it does not matter

On the made-up scans nobody is matched before training (0.0 in every run), so the rule "a final run starts as S does" could only be tested by moving a number by hand (refused, as it should be). On the real scans S starts at .81 to .86 matched. The number is top-1 among all held-out people (`evaluate_real` in warm.py), which does not depend on batch size or temperature; the held-out loss does, and the gate compares it for set-ups A and B only, as the note to gate G2 says. Seeds 1 and 2 start .002 apart, so this check alone would not tell them apart; the gate also checks the seed.

## Not covered

More set-ups, more seeds, a second try of a job that fails, commits, pushes.
