<!-- AMENDMENT START -->
## Change to checks 3 and 4 (27 Dec 2026 19:31 GMT): the limits for noise

**Why, and when.** The first limit for noise (a gain below .005 in one made-up group, and the same for one shuffle of real codes) failed in the rehearsal, on made-up data. In 12 other made-up groups it lay inside the scatter of the test. The change was made after that failure and before any real score. The project's assistant set the new limits (19:29 GMT); it replaced a looser one that I had proposed. The old text stays above, unchanged.

**In place of the noise half of check 3, on this PC before the job is submitted:** 20 new made-up groups of the real size (new seeds; not the 12 already looked at), one run each. Base + pure noise against the base alone, and base + useful signal against the base alone. Passes if the mean gain from noise is within .005 of zero, at most 1 of the 20 noise gains meets the rule for a real gain (at least .02 and the 95% interval above 0; people drawn again), and the signal meets it in all 20. The signal half of check 3 stays in the job as it was.

**In place of check 4, in the job:** F (seed 42) + the small regions of other people against F (seed 42) alone, five different shuffles, shuffled among the 710 training people and among the 272 scored people separately; all 1,000 resamples. For one scan and for both scans, each: the mean gain of the five is below .01, and at most one of the five meets the rule for a real gain. Every shuffle is reported.

If either fails, the job is not submitted or stops, the user is told, and no limit is changed again. Everything else in the rules stands.
<!-- AMENDMENT END -->
