# After the freeze (kept apart: NOTES.md's checksum is in the jobs)
- 28 Dec 19:56 GMT: three training jobs submitted once each (burden-s415-s42, -s1, -s2) by go415.sh, watch.log. Rehearsals: test415.py, trialt415.sh, trial415.sh all pass (/data/natalia/stage415_trial/{t1,j1,s1}.log).
- 28 Dec 20:03 GMT: all three jobs crashed 10 s after their start (about 30 s of graphics card in all; nothing trained or read). Cause: `local415.shares` multiplied stage 212's saved box numbers (int16) past what that type holds; the tests' made-up boxes were int64. Fix: `labels.astype(np.int64)` (local415.py 5e783865859f -> 97ef4359c192). Rules, pass lines and settings unchanged (NOTES.md 71276f123a53). New tests: 1b in test415.py (the saved boxes against a direct sum) and size415.sh (real scan size, saved boxes). First versions kept as *_first*.
- 28 Dec 20:08 GMT: the project's assistant agreed to one more sending of the same three (Natalia's answer of 19:15 covers three networks within 4 GPU hours). If they crash again: stop and tell it.
- 28 Dec 20:20 GMT: all tests pass on the fixed code; sent again as burden-s415b-s42, -s1, -s2 (watch.log.2).

## Result (28 Dec 2026, 21:25 GMT): PASS

Every gate passes (P in every printed digit, R2 and B1 to rounding); `recount415.py` agrees. 2.4 GPU hours in all, the crashed starts included.

| 253 measures, codes, both scans, step 20,000 | reading R2 |
|---|---|
| many small matches | .311 (.311, .308, .313) |
| one match (stage 333) | .266 |
| autoencoder (stage 344) | .247 |

- Ahead of the autoencoder by .064 [.051, .075] (line .03), pairs .056, .069, .065; ahead of one match by .045 [.035, .056] (line .015), pairs .043, .044, .049. The same at stage 333's stopping steps (.061 and .052).
- Described. One scan alone: +.079 (T1) and +.062 (FLAIR) on the autoencoder, +.026 and +.023 on one match. Every kind of measure gains (volumes +.079, area +.063, cortical volume +.066, thickness +.046 on the autoencoder). Own parts of 12 medial temporal measures: +.028 [.013, .045] on the autoencoder; on one match +.013 [-.000, .029], not shown.
- Bias left (of .633): .402 against .431 (autoencoder) and .427 (one match): less by .029 [.020, .038] and .025 [.017, .035]; usual adjustment .020 and .013. **WRONG for the small-matches code (found 29 Dec): this was from T1 alone. From both scans: .388 (usual .462), less than the autoencoder by .043 [.035, .052] and than one match by .039 [.031, .048]; usual .027 and .020. See stage420/AFTER.md.**
- Small matches on validation people: 21-22% right at step 2,000 (chance 3%), 41% at the end; training people 96%. So much is learned by heart, and the gain on new people is there all the same. People matched on the usual match: 99.3-99.6% of validation people (one match: 100%).
- **Not told apart:** places against simply more training signal in the early layers; more content against a code that is easier to read (its effective rank is lower: 35-39 against 47). The autoencoder had no local help of its own. Nothing here says style was removed. 2 mm, three seeds, the much-used 272 people.
