# Own parts from saved codes: what was never read

Asked by the project's assistant, 29 Dec 2026, 08:45:45 GMT. Natalia chose "Run it" on the decision card, 08:50:06 GMT: one processor job, saved codes. No training, no graphics card, group numbers only.
The rule is the one of `paper/own_parts_check_29dec/NOTES.md`, written 08:40:04 GMT before any own part of the tuned autoencoder was read. Unchanged.

**Gate, first.** The matched pair (c: stage 333; e: stage 344, both step 20,000) is read again from its codes. Side by side it must give .075 / .043 (faintest 64) and .112 / .089 (all 253) within .0006,
and stage 418's saved rows (1,000 resamples too) within .0001. Otherwise the job stops before any other code is opened.

**(a) Ruled.** c against the tuned autoencoder (stage 353, random batches, 3e-4, step 40,000), faintest 64, both scans side by side. Lead .015 or more with the 95% interval above 0: LEADS.
Whole interval inside -.015 to .015: ABOUT THE SAME. Anything else: CAN'T TELL. If a lead also lies wholly inside, LEADS comes first. Beside it, without a word: all 253, and both rows with one scan (mean of T1 alone and FLAIR alone).
**(b) Described.** c's two codes averaged (each unit standardised in each scan on the 1,121 training people, stage 314's way) against the tuned autoencoder side by side.
**(c) Described.** Matched and tuned pair with each site's average, then each protocol's, taken out of the codes: learned on the training people, shrunk by n/(n + 5), as in `aside418.average_out`. People whose site or protocol is unknown keep their code.
**(d) Described.** 1 mm, stage 276 against stage 344, both step 20,000, three against three, side by side.

Reader, 982 people, 272 new ones, 253 measures, faintest 64, resamples: stage 418's, unchanged. Intervals: 1,000 resamples of the people, networks drawn again each time. Networks share seeds but not a real pairing.
