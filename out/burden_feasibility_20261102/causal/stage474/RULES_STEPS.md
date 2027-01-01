# Stage 474, addition: does agreement get lost while the networks learn their training people by heart?

Written 30 Dec 2026, while the main reading was running and before any of its results was opened (time in `frozen_at.txt`). Described only, no pass or fail. Saved networks, no training, lab PC.

**Why.** The big match is solved early: every training person is told apart from the 31 others, and then its loss hardly pulls any more. If the training people's two codes already agree almost fully while new people's do not, a stronger pull cannot help much; more varied training or stopping earlier could. If the training people's codes agree no better than new people's, a stronger pull is the thing to try. This decides what training to propose.

**Measured**, for the usual network (333), small + big answered by the own scan (420) and by the other scan (415), three copies, steps 4,000, 8,000, 12,000, 16,000 and 20,000:
- agreement in the 272 new people, as in `RULES.md`;
- agreement in 272 training people (one fixed random draw), the same way: line fitted on about 218 of them, scored on the rest, five folds;
- the reading of the 253 measures, both scans.
For all other networks the agreement in training people at their last step.

**Expected:** agreement in training people rises to above .9; in new people it peaks by step 8,000 to 12,000 and then stays level or falls a little, while the reading still rises.
