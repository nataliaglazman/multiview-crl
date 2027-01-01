### Stage 363: is the scanner why p-tau217's place gets unclear? (no training; one CPU job; rules written 26 Dec 23:34 GMT, before any result; the user: "yes", to "One short job, without training, could show whether the scanner is why. Shall I run it?")

**Why.** Stage 361 placed p-tau217 in both temporal lobes (g04, g06, g09, g10). With site and scan settings adjusted for too, the link stays
but ten regions are left, so the place is no longer clear. There are two possible reasons.

- *Less to go on.* Many more things are adjusted for, and the regions explain 11.3% of what is left instead of 15.3%. Any faint place may
  blur then, a right one too.
- *The scanner made the place.* p-tau217 differs between sites, the scans do too, and the codes show it.

"Site and scan settings" are stage 322's: site, T1 and FLAIR protocol, ADNI4 protocol, phase and field strength. Everything else is as
stage 361 read p-tau217: the sensitive version, T1 codes, three trainings, 10 components a region, age, sex and APOE4 adjusted for.

#### Three tests

1. **Does this happen to places that we know are right?** Stage 361's 156 measures (10 draws each) and 11 lobes (100 draws each), with
   noise added until they are as hard to place as p-tau217: the same evidence, n s / (1 - s), so 17.6% explained in these 701 people.
   Each is grouped before and after the same adjustment. Counted are the outcomes whose first group is like p-tau217's (3 to 5 regions).
   *Lost*: more than 8 regions, or none, after the adjustment, as happened to p-tau217.
2. **Can site and scan settings make this place?** p-tau217 is cut into the part that goes with them and the rest. The site part is kept.
   The rest is (a) shuffled among people, or (b) replaced by a signal seen all over the brain, as strong as p-tau217's link is after the
   adjustment; (c) is (b) with the site part shuffled too. 1,000 tries each, grouped as p-tau217 was at first. Counted: a place like
   p-tau217's (at most 8 regions, at least half of them shared with its four).
3. **Is less to go on enough?** p-tau217 itself with noise added until the regions explain 11.3%, and with people's site and scan labels
   shuffled before they are adjusted for: as many things adjusted for, nothing about the scanner. 1,000 tries. Counted: lost.

#### Rules

- **Was the first place right when it gets lost?** (test 1) *Yes:* at least 80% of the measures' first groups hold a right region, and the
  lobes' first regions are right at least 20 points more often than random ones (stage 361's reading rule C). *No:* under 60%, or under
  10 points. Else *unclear*. A part with fewer than 30 lost outcomes doesn't count.
- **How common is it?** *Usual:* at least 10% lost; *rare:* under 5%. The same bars for test 3.
- **Can site and scan settings make the place?** *Yes:* in more than 5% of (a), or in more than 5% of (b) and at least 5 points more often
  than in (c). Else *no*.

**The word**

- *not the scanner:* test 2 says no, the first place was right when it got lost, and getting lost is usual in test 1 or in test 3. The
  caution in stage 361 is dropped.
- *the scanner could be why:* test 2 says yes, or the first place was not right, or getting lost is rare in both tests. The place is no
  longer claimed.
- *can't say:* anything else. The caution stays.

Added to any of them: *part of the link goes with site or scan settings, more than for brain measures*, if at most 5% of test 1's outcomes
lose as large a share of what the regions explain as p-tau217 does (26%).

Described only: test 1 at the same share (15.3%) in place of the same evidence; p-tau217 with only the site, or only the scan settings,
adjusted for; where its four regions stand among all 1,820 sets of four; stage 361's 80% subsets, now also after the adjustment.

#### Known before these rules (stage 361)

p-tau217: 15.3% explained and four regions before, 11.3% and ten regions after; by themselves g09, g06 and g04 explain most both times.
Faint outcomes without the adjustment: more than 8 regions in 6% at 16% explained, in about half at 8%. First groups of 3 to 5 regions at
16%: 83% of the measures' hold a right region; the lobes' regions are right in 68% (random 43%). Faint outcomes were never adjusted for the
scanner.

#### Expectation, written before any result

Not the scanner 50%, can't say 30%, the scanner could be why 20%. Test 2 says no 85%. First place right when lost: yes 55%, unclear 35%.
Getting lost is usual in test 1 45%, in test 3 75%. Part of the link goes with site or scan settings, more than usual: 60%.

#### Gates

Stage 361's regions and shares for p-tau217, before and after, come out exactly again. The noise gives the wanted share to 1e-9. Stage
322's own gates on people and scores. No subject ID in any file that leaves; only group results come back.

#### Results (job `burden-s363`, 26 Dec 23:41 to 23:46 GMT; read 23:50; all gates pass; `recount363.py` gives the same numbers)

**In one line: can't say, by the rules above, so the caution in stage 361 stays. Adjusting for the scan settings alone changes nothing. Adjusting
for the study site alone takes away a quarter of the link, but the place holds. Only both together blur it. By themselves they can't make it.**

| | result | bar |
|---|---|---|
| 1. known places, as hard as p-tau217, that get lost | 9.1% of 1,256 (measures 6.1%, lobes 12.1%) | usual from 10%, rare under 5% |
| their first place was right | measures 79% (81% where it was kept); lobes 14 points above random ones (26 where kept) | 80% and 20 points |
| 2. site and scan settings make this place by themselves | 0.1% of 1,000 tries (any place 0.9%) | over 5% |
| the same beside a signal seen all over the brain | 6.0%; with the site part shuffled 3.4% | over 5% and 5 points apart |
| 3. p-tau217 just as faint, scanner untouched, gets lost | 5.9% of 1,000 tries | usual from 10%, rare under 5% |

Test 2 says no. Getting lost is neither usual nor rare, and it is unclear whether the first place is right when it happens.

**Part of the link goes with site or scan settings, more than for brain measures.** After the adjustment the regions explain 26% less of
p-tau217. For the known places it is 6% less (the middle one); 1.3% of them lose as much.

Described only:

- *Which labels do it?* Scan settings alone (18 things adjusted for): the same four regions, still 15.3% explained. Site alone (37): the
  same four and g11, 11.6%. Both (52): ten regions, 11.3%. So the site is what weakens the link, but the place only goes when both are
  adjusted for. Each site has its own patients and its own scanners; these labels can't tell the two apart.
- After the adjustment 33% of the 80% subsets give a place (98% before). The four are still named most: g06 in 93%, g04 92%, g09 91%,
  g10 84%, then g11 80%.
- The four are not the four regions that explain most together: number 719 of 1,820 sets before, 581 after. They show much the same thing.
  The best set is g06, g09, g11 and g14, before and after.

**Against the expectation:** can't say had 30%, not the scanner 50%. Test 2 and the loss of link came out as expected. A fainter link is
enough less often than I thought (I gave "usual" 75%).

**Limits.** The noise added to the known places doesn't differ between sites; p-tau217 does, if only because sites recruit different
patients. So part of its larger loss may be that. Test 1's outcomes are repeats of 156 measures and 11 lobes, not 1,256 separate ones.

**What can be said:** p-tau217 goes with something in the temporal lobes that the other regions don't show. A quarter of that link goes
with the study site, and once site and scan settings are both adjusted for, the place is no longer certain.
