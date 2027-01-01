# Stage 426, amendment 1 to RULES.md: hours only

Written 29 Dec 2026, 11:28 GMT, after the speed test and before any network of the pilot was trained; no result has been read. RULES.md (sha256 81b44cc285dc) stays as frozen. The reading rules, the gates and the verdict words do not change.

**Why.** The speed test on a V100 (937 s, .26 GPU hours) measured 1.10 s a step for S and .95 s for T. S needs about 22,400 s, T about 19,900 s with its patterns; the hard stops in RULES.md, 21,000 and 17,500 s, would cut both before the last step. Both arms and the speed test come to about 12.0 GPU hours; Natalia approved 11 at most.

**What changes under "Hours".**
- S: hard stop 24,000 s over all its starts. S alone with the speed test is 6.9 GPU hours at most, inside the 11 approved. S is sent now.
- T: hard stop 21,500 s, and T is sent only if Natalia allows 13 GPU hours in all (then 12.9 at most). The submit script refuses T without the file APPROVED_13H.
- If Natalia does not allow it, T is dropped for its cost, not for anything seen, and S is read alone (file DROPPED_T). rule.txt then says of T "the run is not there"; that is not a failed run. The words "one of two chances" stay in S's verdict.
- The scoring job runs once, after T has ended or has been dropped. S is not read before that.
- As before: a failed job is not sent again without a new yes.

**Natalia's answer, before anything was sent.** 29 Dec 2026, 11:30:55 GMT, on the card "Raise the parcel pilot's limit from 11 to 13 GPU hours?": "Yes, 13 hours at most" ("Both additions run as you chose, about 12 GPU hours in all, and you get an answer on each."). So both arms are sent, each once: S with 24,000 s, T with 21,500 s, 13 GPU hours in all with the speed test. T is not dropped.
