# Rules: large public networks on their own, in the count of 245 measures

Written 28 December 2026, before any bias number of a public network on its own exists.

**Question.** Our own networks are small and trained on 1,121 people. Does a large network that was trained on 114,000 head scans, used as it is, leave a study with as much bias?

**Known before.** Beside our sixteen region networks, the public SimCLR network raises the count from 52 to 86 of 245 measures (stage 376, exploratory). No public network was ever scored on its own for bias.

**Codes.** The four public networks of OpenMind (Wald et al., 2025) whose features stage 384 takes from our people's scans: SimCLR, VoCo, MAE and S3D. Frozen, nothing trained. The same features, regions and people as in stage 384, both scans side by side, each network on its own.

**Test.** The causal test behind the count, unchanged (stages 371 and 376): each FreeSurfer measure in turn drives a simulated treatment and outcome with a true effect of 1, the code is adjusted for instead of the measure, the gentler adjustment (a tenth of the usual penalty), scored on the 272 new people. "Halved" means that at most half of the measure's own bias with nothing adjusted is left. The 245 measures leave out the same eight whole-brain totals.

**Check first.** The program must give 52 of 245 again for our sixteen region networks (middle of three runs) and 86 with SimCLR beside them. If either count is off by more than 2, stop and look for the reason.

**Rule**, for the best of the four networks on its own:
- Fewer than 123 of 245 halved (less than half of the measures): the paper says that large public networks do not close the gap either, and gives the lowest and the highest count.
- 123 to 145: the paper says that a large public network gets further than our own, and still leaves more than half of the bias for the rest.
- 146 or more (the yardstick, FreeSurfer's measures of other regions): the claim shrinks to networks trained on one study. The abstract and Section 4.5 then say so.

**Described only, no claim:** the mean bias left over all 253 measures, the count by kind of measure, how many measures end at .10 or less, and one more code: our sixteen regions and all four public networks together, as the most that we could do.

**Cost.** About one CPU hour on the cluster, inside the "1 to 2 CPU hours" that Natalia approved on 28 December at 08:43 GMT. No graphics card, no training. Only counts and averages leave the machine.

---

**Added 28 December 2026, 10:50 GMT, before I saw any bias number of a public network on its own.** Stage 384 saved each public network's features in two forms: cut to 512 numbers (as wide as our codes) and uncut. The uncut form reads the measures better (SimCLR: mean R² .41 against .37). To be fair to the public networks, the count uses both forms, and the rule above goes by the best of these eight codes, whichever it is. The same network with random weights, cut and uncut, is described beside them.

If stage 384's own bias job already holds these codes, with the gentler adjustment, both scans, the 272 new people and all 253 measures, the count is taken from its saved results, after the same check (52 and 86). Nothing is then computed twice.

**Second addition, 28 December 2026, 10:52 GMT, still before any bias number of a public network on its own was seen.** This is stage 395 on the lab PC. Stage 384's bias job holds the four networks cut to 512 numbers, but not the uncut ones.
- **Check first:** stage 384's results must give 52 of 245 again for our sixteen region networks (within 2). The count of 86 cannot be checked there, because it came from an older copy of the SimCLR features (stage 256). The new copy's count beside our regions is reported next to it, whatever it is.
- **To stay inside the approved time,** one job scores the four uncut networks with both scans and the gentler adjustment only, one after the other: SimCLR, VoCo, MAE, S3D. It stops itself after 80 core minutes in all. A network that is not finished by then is left out, and the paper says so. The random-weights network and the code that joins everything are not run.
- The rule stays as it is, for the best of the codes that were scored.
