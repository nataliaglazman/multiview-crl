# Stage 406, amendment 1 (drafted 2026-12-28 16:53:17 GMT; approved by Natalia 17:13:51 GMT: "Correct the check and finish" on the card "Change one safety check after it failed, and finish the bias test?")

The bias job (16:28 to 16:50 GMT) finished all 24 pieces, then stopped at gate B1: 7.0e-04 against a line of 5e-4. No bias of any arm, and no comparison, has been read: only the gate's distances of three contrastive codes (seeds 42, 1, 2) against stage 371.

What was off: one measure (ST112SV) in one run (seed 1), over the line in 7 of 759,759 values, all in resamples. Over all the new people it is 1.5e-04 off. The other 758 measure-by-run pairs agree within 5e-7. Mean over the 253 measures: at most 2.7e-06 off in any resample. Likely cause (not tested): two penalties that score the same up to rounding, one chosen in stage 371 and the other here.

Stage 384's gate, which the rule was taken from, compares the bias over all the new people. I coded it over every resample, which is stricter; the frozen text of B1 names neither.

Change: B1 is computed over all the new people, line unchanged (5e-4). Everything else is the frozen program. Only the last step runs again, on the 24 finished pieces.

21a6997e485ae59a943976042c9af4a81187ef4084e29d343e84ec0fb908a217  read406b.py
faa6f0ff6c1906fca4cc6e0318da11d2192b554fdca355bf980367afeb7d3fa0  job_biasresult406.sh

Beside Natalia's answer the card said: "One CPU job of a minute on the cluster (burden-s406-biasresult), once. The check then looks at all 272 people, as in stage 384. The report will say it was changed."

Both versions of B1 are reported: over all the new people (decides) and over every resample (7.0e-04, for the record). If the job stops again it is not sent again. The finished pieces hold no penalties, so the cause stays "likely".
