# Stage 418: every attempt to recover the faint factors since Natalia's yes (28 Dec 2026, about 20:42 GMT)

Natalia's words: "To recover the faint factors, you may use up to 30 GPU hours in total on the cluster, plus processor jobs, without asking me before each run. This covers training and reading networks on the ADNI scans, with or without drawn spots, with changed scans, losses or codes, and with people mixed during training. Rules are written first, every attempt is counted, and you stop and ask at 30 hours."

All attempts are scored on the same 431 people. A winner is confirmed with new networks and freshly drawn spots.

| attempt | what | rules frozen | GPU hours | result |
|---|---|---|---|---|
| A | equal spread, 512 loudest patterns, no network | frozen.sha256 | 0 | first draw IN PART: T1 .35, FLAIR .85 (as drawn .03, .53). Fresh draw 8 mm NOT CONFIRMED: .24, .83 |
| B | untrained networks on four inputs | frozen.sha256 | 0 | described; the spots reach no untrained code from the scans as drawn |
| C | equal spread, numbers that predict the other scan, no network | frozen_b.sha256 | 0 | first draw HOLDS: .41, .84. Fresh 8 mm NOT CONFIRMED: .33, .81 |
| D1 | three levels of detail, 512 loudest patterns, no network | frozen_e.sha256 | 0 | HOLDS .55, .85; fresh 8 mm CONFIRMED .47, .84 |
| D2 | three levels, numbers that predict the other scan, no network | frozen_e.sha256 | 0 | HOLDS .60, .84; fresh 8 mm CONFIRMED .52, .83 |
| E1 | one straight-line layer, contrastive loss, three levels | frozen_g.sha256 | 0 | HOLDS .46, .82; fresh 8 mm CONFIRMED .41, .79; 10 mm holds .58, .83; 5 mm not found -.02, .16 |
| E2 | the same on equal spread | frozen_g.sha256 | 0 | IN PART .29, .80; fresh 8 mm NOT CONFIRMED .24, .77; 10 mm holds .42, .81 |
| B2 | untrained networks on three-level inputs, to pick G1's input | frozen_h.sha256 | 0 | three levels turned up .42, equal turned up .37, three levels .16 |
| real | equal spread on the 253 real measures | frozen_d.sha256 | 0 | NO GAIN WORTH HAVING: .015 less bias than the patterns as they are; .014 MORE bias than the contrastive codes |
| real 2, H | D1, D2, E1 on the 253 measures; aligned scans | frozen_j.sha256 | 0 | NOT A FIX: D1 .026 less bias than plain patterns, D2 .007 MORE bias than contrastive; beside contrastive no gain that counts (+.006); aligned scans no gain |
| real 3, I | the scan itself with labels; stage 415's codes beside E1 or D2 | frozen_k.sha256 | 0 | small matches beside E1 or D2 leave MORE bias: not a fix |
| J | local detail (seven maps of fine detail nearby) beside the codes, 253 measures | frozen_l.sha256 | 0 | contrastive + 128 local against + 128 plain: bias .011 less, NO GAIN WORTH HAVING; R2 +.017 HELPS; lesion load +.066 HELPS. Local detail alone (512) reads .319, contrastive .053 [.037, .067] less |
| scattered draw | spots at a random place in every person: local detail, three levels + local detail | frozen_s.sha256 | 0 | THE DRAW CANNOT TELL (labels on the maps .21 from FLAIR, nothing from T1; .50 needed). FLAIR: local 512 .16, three levels .01, plain .00 |
| graphs | causal graph test with local detail beside the codes | graph/frozen_g.sha256 | 0 | better in 3 of 8 comparisons |
| F | three levels on stage 414's simulated brains | sim/frozen_f.sha256 | 0 | the three-level patterns read the dimmed spot in 3 of 3 sets, processor only |
| G1 | many small matches on three levels turned up, usual moves, seed 42 (arm a; b, c, d, e on hold) | g1/frozen_i.sha256, frozen_m.sha256 | .94 | MUCH WORSE: R2 .197 against .311, -.114 [-.132, -.096]; .063 more bias. Stops |
| L1, L2 | the code must also say the local detail, with (L1) and without (L2) the small matches, seed 42 | l1/frozen_p.sha256, frozen_q.sha256 | 2.33 (4,279 + 4,105 s) | L1 DOES NOT HELP (+.010). **L2 HELPS THE READINGS: R2 .323 against .268, +.055 [.044, .067]; bias .461 against .481, .020 [.015, .025] less: CAN'T TELL**; about equal to 512 local-detail numbers alone (.319). One program so far. Seeds 1, 2 running (about 2.3 h) |
| K | local detail at 1 mm, whole brain and by region | frozen_fine.sha256 | 0 | whole brain: bias .014 less, NO GAIN WORTH HAVING; R2 +.021 HELPS. By region: bias .010 less, NO GAIN; R2 +.010 CAN'T TELL; own variation +.007, NO GAIN. Its scanner table is void (RULES_C.md) |
| M | local detail alone against contrastive on two new splits of the people (two new networks); question 2: L2 on the same splits | splits/frozen_n2.sha256, splits2/frozen_n3.sha256 | 1.45 (2,568 + 2,647 s); question 2: 2.30 (4,146 + 4,133 s) | **question 1 CONFIRMED: R2 +.063 [.050, .077], bias .029 [.024, .034] less.** Question 2: the targets' job stood still on node dgxa100-c for an hour, sent again 04:42 |
| N | local detail beside the paper's own simulated codes | simn/frozen_n.sha256 | 0 | running on the lab PC since 03:46 |
| L5 | control: the second task without the match, seed 42 | l5/frozen_p5.sha256 | 1.16 (4,166 s) | read 06:22: R2 .299; L2 above it by .024 [.018, .030], bias .019: the match adds something |
| L6 | control: L2 with plain patterns as the task, seed 42 | l6/frozen_p6.sha256 | .89 (3,206 s) | read: R2 +.006 against usual; L2 above it by +.049 [.035, .060]: LOCAL DETAIL MATTERS |
| L2, seeds 1, 2 | the winner's two copies | l4 | 2.25 (4,066 + 4,031 s) | read 05:22: **three copies R2 +.055 [.045, .065] HELPS; bias .0197 [.015, .024] less, CAN'T TELL (.02 needed)**; graphs BETTER, one scan +.071, both +.098; scanner in the model: R2 +.055, own +.029. A second program agrees |
| arm 9 | control: autoencoder with the same task, seed 42 | l8/frozen_p8.sha256 | 1.75 | trained, read 06:19: R2 .311 against the usual autoencoder's .247 (+.064 [.051, .076]), L2's three +.009 [.004, .014] above it; bias .471 / .368 |
| arm 9, seeds 1, 2 | the autoencoder with the task, two more copies | l8b/frozen_p8b.sha256 | about 3.5 | sent 06:23 |
| - | L2 against the usual code with 256 local-detail numbers beside it (described) | after/ | 0 | **L2 only +.010 [.004, .019] R2, bias .002 [-.002, .005], faint third +.018, gentler .021** |
| arms 7, 8 | yardstick 3, version 2: labels only; match + labels; described only | l7/frozen_p7.sha256 | 1.75 (3,116 + 3,186 s) | read 05:47: labels only R2 .278, match + labels .290, L2 .323; reader on unseen people only: .250, .252 (last step .275), L2 .235, usual .183 |
| 24 (L2X-ii, main) | L2, but each code says the OTHER scan's local detail, as its own network sees it | l9/frozen_p9.sha256 | about 1.1 | read 06:22: readings HELPS +.025 [.016, .035]; bias NO GAIN; style NOT SHOWN; .030 below L2; its task learned by heart (error 1.06/1.15 in other people) |
| 25 (L2X-iii) | L2, but each code says the part of its own detail that a fixed line shares with the other scan | l9/frozen_p9.sha256 | about 1.1 | read 06:22: readings HELPS +.051 [.041, .062]; bias .018 less, CAN'T TELL; style NOT SHOWN; .004 below L2 |
| - | target check: which patterns a second task should hold (no network) | both/frozen_t.sha256 | 0 | described: both kinds read R2 .305 (local 256 alone .292), spots .38 / .83 (.02 / .68), bias the same |
| - | target check, part 2: 128 + 384, and the part both scans share (no network) | both2/frozen_t2.sha256 | 0 | read 06:04: nothing beats 256 + 256 (R2 .305): 128 + 384 .294, shared part .289 / .296; spots from T1 .47, .50, .33 against .38 |
| - | check without labels on the 130 simulated codes | simb/frozen_sb.sha256 | 0 | **FAILS ITS BAR: flags 67 of 67 incomplete, clears 0 of 33 complete; ranks 82 of 120 pairs** |
| - | check without labels: does own local detail add to a code when the OTHER scan is read? 431 new people, no measure used | blind/frozen_b.sha256 | 0 | **R1 yes: usual code's gap +.034 [.029, .038] / +.032 [.028, .036]; R2 yes: L2's gap -.002, its code alone +.073 [.068, .079]; attempt 24 NOT SHOWN (gap .022), attempt 25 yes (gap -.003, +.075)** |
| - | worst mixture of the task's numbers that a code doesn't say (described) | worst/frozen_w.sha256 | 0 | read 05:36: L2's worst mixture .55 T1 / .22 FLAIR by its trained line, .31 / .15 by a fitted one (usual .81 / .85); the worst three say nothing of lesion load or the 253 measures |
| - | does the check without labels rank codes? (described) | order/frozen_o.sha256 | 0 | **NO: rank correlation +.32 over 28 networks, -.60 needed** |
| 26 (M) | second task on simulated brains with the dimmed spot, own or other scan's detail | m26/frozen_26.sha256 | about 6 if all 7 networks | Natalia's yes 06:16 GMT; seed 6 of both versions training on the lab PC since 06:17. Flaw seen after the start: on these scans the random moves make the patterns 20 times as variable, the task asks mostly for the move |
| 27 (R) | local detail by region | - | 0 | read in K before the rules, described only: R2 .027 less than 512 whole-brain numbers; .015 [-.036, +.002] less than the region networks, own variation .029 less |
| 28 (P) | local detail beside the public network | - | 0 | read before the rules, described only: bias -.003 [-.006, +.001], R2 +.008 [-.002, +.018] |

Described only, no rule, not counted as tries: side by side and the scanner (`RULES_S.md`; its scanner table is void, redone in `RULES_C.md`), random filters (`RULES_R.md`), yardstick 3: the same encoders trained with labels (`labels/RULES_Y.md`, about .4 GPU hours, ready).

**Later on 29 Dec (GMT):**

| what | folder | GPU hours | result |
|---|---|---|---|
| L2 on two new splits (question 2 of M) | splits2/ | in M | 06:26: **CONFIRMED ON NEW PEOPLE: R2 +.065 [.054, .076], bias .023 [.019, .026] less, worth having.** Against 512 local-detail numbers alone: R2 +.001, bias .006 more, own parts +.012, faint third +.027 |
| 26: M-other, seed 6, first numbers | m26/ | .10 | stopped at step 2,150: its numbers were 95% the random move. Counts as a try, no factor read |
| 26b: M-own-2, M-other-2, seed 6, corrected numbers | m26/frozen_26b*.sha256 | running since 06:33 | look before training: median share between people .11 T1, .14 FLAIR; the spot from one moved scan .02 T1, .37 FLAIR: GO |
| headline codes, site averages out (described) | county/ | 0 | regions 52 to 31, public uncut 97 to 58, regions + local detail 48, autoencoder 11 |
| R's missing bias: 512 numbers of 1 mm local detail, whole brain | county/back/one_bias.txt | 0 | bias .452, .006 [.001, .013] less than the region networks, gentler .017 less. Closes R (27) |
| five readings of networks that exist | five/ | 0 | sent 06:51 |
| random filters | AMENDMENT_R.md | 0 | sent 06:52 |
| three against three | three/ | 0 | first part sent 06:52 |
| style, one scan changed on purpose (seed 42) | five/, style.txt on the cluster | 0 | 07:04: brightness read .586 usual, .735 L2, .620 attempt 24, .712 attempt 25: **24 HOLDS LESS STYLE**, 25 not shown; plain autoencoder least (.354); moved scans cost L2 .092 |
| table of codes on three splits (described) | tab/back/result.txt | 0 | L2 R2 .320 / .319 / .321, 512 local numbers .319 / .318 / .319; L2 ahead on the faint third only; T1 protocol easier told from L2 |
| the match law | RULES_law.md, law/ | 0 | prediction 1: 3 of 9 (ADNI only); 2: HOLDS 4 of 4, barely, but the spot (.789) is above the law's own level (.58); 3 holds, could hardly fail |
| where contrastive leads | RULES_where.md, where/ | 0 | **HALF**: agreement +.025 [.008, .034], loudness not shown; the two go together at .87; a proportional lead explains it too |
| style taken out of finished codes | RULES_styleout.md, styleout/ | 0 | sent 07:11 |

**Running total, 29 Dec 06:07 GMT:** ended 17.73 (own .94, stage 402 .65, L1 and L2 2.33, new splits 1.45, L6 .89, L2 seeds 2.25, L5 1.16, arms 7 and 8 1.75, attempts 24 and 25 2.26, arm 9 1.75, L2 on the new splits 2.30). Running since 06:18 to 06:23: attempt 26's first two (about 1.5) and arm 9's two copies (about 3.5), together about 22.7. Attempt 26 would make about 24. The coordinator is asked before anything above 26, Natalia at 30.
- 07:28 price of a factor, ADNI (RULES_price.md, price/back): prediction 1 HOLDS 3 of 3; middle price 0 (usual), .08-.11% (L2); below 1%: 248-250 / 239-241 of 253. No GPU.
- 07:36 random filters (AMENDMENT_R.md, back_r): AS GOOD and HELPS, both draws; 512 against local detail +.003/+.008, against usual +.056/+.060; bias .024/.026 less; with the sign kept -.047. No GPU.
- 07:36 price by agreement (price/RULES_groups.md): starts at about .75 (usual), .67 (L2); 0 below .54 but only 5 measures there. No GPU.
- attempt 30 (stage413/RULES_attempt30.md): rules frozen, script ready (stage413/run30.sh), NOT started: Natalia's yes asked for at 07:36.
- 07:56 attempt 26, M-own seed 6: spot own part T1 .15 / FLAIR .73 at the end (as drawn .00/.04); below .40 from T1, so it cannot hold; HARM burden .051, thickness .059 (one seed).
- 07:50 8 mm layer (five/): contrastive LEADS autoencoder +.063 (3 copies), with task on both +.019 (1 copy); no fading on ADNI by step; M5 mixtures: at most 1 in 10 wanted. No GPU.
- 07:41 M3/M4 on ADNI: pull below room for 253 of 253 (usual, 3 of 3). No GPU.
- 07:56:08 attempt 30 arm A started (seed 6, turned up, look-alikes); arm B held.
- 08:02 style out (RULES_styleout.md, styleout/back): STYLE IS OUT yes, NOTHING LOST yes, HOLDS ON MOVED SCANS no (cleaned L2 .236, usual .257). No GPU.
- 07:59 two autoencoder copies with the task ended: 5,926 and 5,909 s = 3.29 GPU h. TALLY 08:03: 17.73 + 3.29 + 1.75 (PC card since 06:17:50) = 22.8 h.
- 08:10 M6 (RULES_M6.md, moved/back/steps.txt): training confusion .042 at step 2,000 to .011 at 20,000; pull above room for at most 11% of measures; ADNI's faint third still grows, so the pull/room account does not describe ADNI. No GPU.
- 08:15 price, simulated (price/sim.txt): prediction 2 HOLDS 4 of 4, prediction 3 FAILS 0 of 4 (spot 7th of 8 from the lowest). Half moves: STOPPED at my check (1.44e-6 against 1e-6), result unread, asked. No GPU.
- 08:17 half moves (RULES_half.md, half/back): HOLDS WITH A FITTED READER +.034 [.026,.043] on full moves; reader on scans as they lie: half moves L2 -.018, full -.023 against usual. No GPU.
- 08:27 which patterns show the spot after a move (m26/sets): none; best T1 .04, average of 8 moves .25; REPEATED. No GPU.
- 08:27 attempt 31b (RULES_attempt31.md, l31/) sent, seed 42; 31a waits for attempt 26's pair.
- 08:32 three against three (three/back): L2 vs autoencoder+task ABOUT THE SAME, both scans +.010 [.005,.015], one scan +.014 [.009,.018]; bias .009/.014 less. aim91/92 with export 6,368 and 6,357 s = 3.53 h (.24 more than counted).
- 08:29 attempt 31b training (job aim3142b; the first job stopped before training, name clash).
- 08:36 8 mm layer, three copies each (five/back/three_result.txt): L2 vs autoencoder+task ABOUT THE SAME +.014 [.009,.021]; without task contrastive LEADS +.063. No GPU.
- 08:37 attempt 26 pair, seed 6, last step: M-own-2 spot T1 .359 / FLAIR .783, no harm (thickness -.037); M-other-2 .002 / .552. Best M-own-2; none reaches .40. 31a waits for the coordinator's word.
- 08:40 31a (own scan as it is, seed 6) training on the lab PC since 08:39:54; reading script m31/score31.py frozen before its end.
- 08:42 halved counts (halved/watch.log), as it is / site averages out: contrastive 18/10, + task 47/32, autoencoder 19/not made, + task 52/33 of 245. No GPU.
- 09:02 along-training on moved ADNI scans (moved/back/again.txt): pull above room for few faint measures also on moved scans; no simple reason. No GPU.
- 09:04 BENDS part B (bends/sim.txt): prediction 1 holds (tiny for loudest patterns), 2 fails (holds for true factors only); bends do not agree better than the spot on average. Part A sent 09:00 but UNOPENED until the coordinator's word; C1/C2 own job (bends/go_cond.sh).
- 09:04 attempt 26 step table (m26/read_pair.log): M-own-2 spot T1 .34 at 16,000, .36 at 20,000.
- 09:12 BENDS C1/C2 (bends/back/cond.txt): prediction holds, 0 of 253 own parts above the square (.982); cut-off .786 as they are, .705 moved (with products). Part A still unopened.
- 09:14 BENDS part A (bends/back/adni.txt) opened after D was frozen (09:13): idea DOES NOT HOLD on ADNI; (a) -.177, (b) -.274, (c) -.112, all the other way. D sent (burden-s418-first).
- 09:21 BENDS part D (bends/back/first.txt): d1, d2 FAIL. Part E sent twice (thrown: old e2, unopened; thrown2: share lost).
- 09:23 BENDS C3 (bends/sim_c.txt): holds; spot own part .794 < .961, but 6 of 8 own parts are below too. E (thrown3) and F (level) frozen and sent; earlier E outputs unopened in bends/unopened_E.
- 09:21 attempt N's bias step was ended by the PC running out of memory (200 of 231 kept); goes on by itself with 3 workers (simn/run3.log).
- 09:28 BENDS part E (bends/back/thrown3.txt): CAN'T TELL (readers disagree); main: e1, e3, e4 hold, e2, e5 fail.
- 09:30 attempt 30 arm A, seed 6 (../stage413/read30_b.log, read30.txt): spot .547 T1 / .702 FLAIR at step 20,000 (random batches .12/.50): rule 1 passes for this seed, no harm; directions run out at .596 (.805). Arm B queued by rule (queue30b.sh). Seeds 7, 8 of A asked for.
- 09:31 BENDS part F (bends/back/level.txt): f1-f4 FAIL with the main reader; D's gap was the reader fitted on training people (learning by heart).
- 09:31 attempt 31b trained, 3,690 s (1.03 h). GPU about 25.5 h at 09:31. Reading sent (read31/watch.log).
- 09:32:36 arm B began by itself; stopped about a minute later because the coordinator put arm A's seeds 7 and 8 first (relay 09:32:36); its log is in ../stage413/stopped_0932. Queue: A7, A8, then B (queue30c.sh). New stop 29.5 GPU hours.
- 09:33 BENDS G1 (bends/sim_level.txt): (g1) holds, spot's own part agrees least on moved scans (.600); level .239. G2 stays closed (part G dropped).
- 09:42 STAGE 189 read (s189/back/result.txt): CAN'T TELL. 253 measures, halves of 272: .085 against .071, +.0142 [+.0038, +.0263], pairs +.025/-.001/+.018; usual reader +.0044; faint own parts nothing; lesion volume +.057, 3 of 3 (described).
- 09:47 BENDS part H, seed 6 (bends/sim_alike_6.txt): h1 FAILS (-.017), h2 holds. In-batch spread at step 2,000: brain .12, spot 1.00.
- 09:40 fine-detail row (bends/back/fine.txt). Arm B seed 6 began 09:40:01 beside seeds 7, 8.
- 09:52:12 GMT the PC ran out of memory: stage 426's trainer (another thread) killed by the system; my arm A seed 8 crashed at step 2,000 (segmentation fault). 09:54:34 arm B stopped by me at step 2,450 (memory). Partial files in ../stage413/stopped_0955. Seed 8 again from 09:54:41; arm B after seed 7 and with 12 GB free (queue30d.sh). Reported.
- 10:03 ATTEMPT 31b read (read31/back/result.txt): lines 1 and 3 hold, line 2 fails (R2 -.016 [-.027, -.004], usual bias +.018): NOT A BETTER VERSION. Moved scans +.066; move read .001 against .684; against the usual network +.039. Seeds 1, 2 not started.
- 10:33 BENDS part N read (bends/back/things.txt): n1 FAILS, n2 FAILS (own reader; small matches and regions don't bring back the directions between .2 and .6; regions read the shared ones worse, .205 against .279 at .4-.6). K, M, L sent one after another.
- 10:29:51 attempt 31a trained (m31/seconds.txt). 10:24 arm A seed 7 trained. 10:27:42 arm B seed 6 started.
- 10:40 BENDS part K read (bends/back/near.txt): k1 (.64, .63, .65) and k2 (.94, .93, .94) HOLD; but the code's ten loudest directions are as alike as on the simulated brains (.51-.56 against .50).
- 10:39 arm A seed 8 trained (2,658 s, beside others).
- 10:41 M and L refused themselves (rules file extended by part P in between); refrozen and sent again 10:42.
- 10:47 attempt 30 arm A seed 7 read (../stage413/read30_after7.txt): .559 T1 / .692 FLAIR (random .12/.50): rules 1, 2, 4 pass for this seed. Part H seed 7: h1 fails (-.016), h2 holds.
- 10:50 BENDS part M read (bends/back/loud.txt): PREDICTION HOLDS, median region 6 above .6 (whole brain 31).
- 10:53 BENDS part Q read (bends/back/fineness.txt): q1, q2 HOLD, q3, q4 FAIL; VERDICT on ADNI both kinds of network miss what is fine.
- 10:55 BENDS part L read (bends/back/grow.txt): l1 FAILS (middle groups fall), l2 HOLDS; .2-.4 rises by .03.
- 11:02 BIAS of attempt 26's codes (bias26/run.log, described): none +.078/+.071; M-own-2 +.048 [-.059,.156] / -.028 [-.129,.073] (too wide to tell); M-other-2 less than none by .027 [.001,.053] and .045 [.023,.066]. Attempt N restarted.
- 11:03 ATTEMPT 30 ARM A: HOLDS, 3 of 3 (../stage413/read30_after8.txt): .547/.702, .559/.692, .546/.690; rules 1, 2, 3 hold, no factor falls by more than .05. Same 1,000 test people in all copies. GPU about 27.0 h.
- 11:04 ATTEMPT 31a read (m31/read31a.log): spot .513 T1 / .803 FLAIR at step 20,000 as drawn, no harm: REACHES THE BAR (one network). Asked before seeds 7, 8 (6 h of the card of 06:16 would be passed). GPU about 27.2 h.
- 11:09 Natalia's card of 11:07:10 GMT: limit 38 GPU hours (own stop 37.5). 31a seeds 7, 8 started side by side, frozen as seed 6. Then attempts 34, 33, seed 6 first.
- 11:26 ATTEMPT 30 arm B, seed 6 (as drawn, look-alikes): spot .00 T1 / .08 FLAIR: STOPS. No harm. Rule 3 fails by .001 (.099 of .10). Arm B seeds 7, 8 not trained.
- 11:17 ATTEMPT 34 frozen (coordinator's full rules of 11:15); queue34.sh waits for 16 GB free.
- 11:40 lab PC: with Natalia's yes (card, 11:37:52 GMT) stopped 1348689-92 and removed the 9.1 GB folder of stage 391's ended program; joblib's cleaner removed that program's other temporary folders too.
- 11:50 BENDS part R read (bends/back/inner.txt): r1 FAILS (+.079, +.089, +.067; .08 needed), r2, r3 HOLD; VERDICT the last step isn't where it is lost. Untrained inside .283, contrastive inside .358.
- 11:54 ATTEMPT 30 arm A CONFIRMED in 1,000 new people (../stage413/fresh30.txt): weaker scan .526/.543/.524, above partner .420/.388/.444; other factors -.031 to +.032; 512 patterns alone .489/.656.
- 11:55 BENDS part P frozen and sent (regions_bends.py; a second look after N failed).
- 12:04 BENDS part P read (bends/back/regions.txt; second look after N): p1-p4 ALL FAIL; above .4: usual .021, task .050, regions .041, 1 mm whole .018, small matches .007.
- 12:11 BENDS part S read (bends/back/S_result.txt): s1 FAILS (+.014, +.015, +.010; .015 needed), s2, s3 HOLD; VERDICT adds nothing worth having beside simple filters (gain .013, bias .007).
- 12:14 parts V (cluster) and W (PC, after U) frozen; run_U.sh and run_TW.sh wait for their turn.
- 12:19 part X (one scan's layer, other scan's side) frozen and sent.
- 12:43 BENDS part V read (back/trace.txt): v1, v2 HOLD (inside .348 at 2,000, .358 at 20,000; share of way .92/.77/.89).
- 12:43 BENDS part X read (back/cross.txt): x1 HOLDS (+.060 [.053,.068]); x2 FAILS (+.031, +.021, +.024; .025 needed). Autoencoder inside .034 below its start; contrastive code .140 = inside .130.
- 12:51 part Y (OTHER and DIFF targets; lookup of FreeSurfer from one scan alone) frozen and sent.
- 12:53 ATTEMPT 31a HOLDS 3 of 3 (m31/read31a*.txt): .513/.803, .521/.796, .555/.760 as drawn; no harm (largest fall .015). GPU about 29.0 h.
- 12:58 confirmation of 31a in the new people frozen (../stage413/RULES_fresh31.md, fresh31.py), started.
- 13:02 ATTEMPT 31a CONFIRMED in 1,000 new people (../stage413/fresh31.txt): .474/.787, .505/.802, .584/.750; none .00/.00, .00/.08; largest fall .016.
- 13:19 ATTEMPT 33 seed 6 (../stage413/read34.txt): contrastive 128 .54/.66. ATTEMPT 34 seed 6, first kind (512, turned up, look-alikes): spot -.01/-.01; lead +.558 [.519,.606]; gate passed for this kind only. Two other kinds still to be read.
- 13:22 described: rebuilding error on others, turned up: autoencoder 512 .0155 (20k), 512 patterns .0061, 128 patterns .0092 (../stage413/patterns_error.py): the autoencoder is far from done.
- 13:25 rules 11-16 of attempt 34 frozen (RULES_attempt34b.md); 512 autoencoders seed 6 at 20k: spot -.009/-.011 look-alikes, -.009/-.007 random, -.004/.007 as drawn. Rule 9: look-alikes for 128. queue34b/34c running (13:25/13:28).
- 13:28 BENDS part Y read (bends/back/share.txt): y1 FAILS (5 of 6; mean +.036), y2 FAILS (-.020, -.017; -.03 needed), y3 FAILS (+.022/+.028; .05 needed). Lookup still running.
- 13:32 part T read (bends/inbatch_T.txt): t1 HOLDS, t2 FAILS, t3 HOLDS: sentence not used.
- 13:42 read34.txt (three 512 kinds, seed 6, every step): AE never above .00; lead over the best kind +.551 [.507,.594]; gate passed; not trained out. Run:ai login expired, Natalia asked; retry_Z2.sh sends part Z after it.
- 13:40 strong34.py (reader for rule 13's long runs) written and frozen before any long run started.
- 13:46 part Z: additions of the 13:42 relay in second_bends.py (second_more.txt), tried on made-up numbers; frozen again; waits for the Run:ai login.
- 13:50 rule 17 (straight-line match, 128 numbers) frozen, cca34.py fit started, nice 19.
- 13:52 penalty fault of stage 431 looked for (relay 13:50): a, b, c not hit; first scanner tables were, void since 02:25 (RULES_C.md).
- 13:57 part Z sent 13:55 (login works again). Part AA (scanner out of the lead inside) frozen, sent when Z has ended.
- 13:59 BENDS part Z read (back/second.txt, second_more.txt): z1 FAILS (1 mm smallest pair just under .02; 2 mm holds), z2 FAILS (+.034/+.020), z3 HOLDS 9 of 9. Second scan adds +.001/+.005 to the contrastive code, about .03 elsewhere.
- 14:08 rule 17 read, seed 6 only (../stage413/cca34.txt): tuned CCA 128 spot -.01/-.01, 512 .42/.64; trained line 128 .24/.35; contrastive 128 .54/.66. Verdict waits for seeds 7, 8.
- 14:14 BENDS part U read (bends/U_result.txt): u1 FAILS (12 of 24), u2 attempt 31 HOLDS, look-alikes NO GAIN SHOWN (2 of 3), u3 HOLDS, u4 both HOLD; total bias HIGHER with the fine-detail task (.13-.16 against .11), lower with look-alikes.
- 14:18 part U's full table sent to the coordinator (bends/table_U.py, U_table.txt; no new run).
- 14:29 part AA read (bends/back/scanner.txt; processor only): aa1 to aa4 HOLD, leads fall by 6 to 15%. Limits said: codes with both scans show no clear lead on the 253 measures (.006 and .007), one scan saying the other's side at 1 mm is only .005 above the untrained start inside, aa1 scored on 219 of 272. The smallest penalty won for 41% of the patterns in the worst set; the program did not keep which: penalty_bends.py (RULES_AA2.md, frozen 14:33) looks.
- 14:29 attempt 34, eight short trials (3,000 steps, error on others): 512 numbers 1e-3 still .0126, 1e-3 moved .0143, 3e-4 still .0148, 3e-4 moved .0159; 128 numbers 1e-3 still .0133, 3e-4 still .0157, 1e-3 moved .0158, 3e-4 moved .0168. Long runs of 1e-3 still, both widths, seed 6, up to 60,000 steps.
- 14:32 parts U2 and U3 frozen (bends/RULES_U2.md, RULES_U3.md, study_U2.py, frozen_U2.sha256): studies and graphs in the 1,000 newly drawn people, contrastive against autoencoders.
- 15:04 attempts 33/34 with 128 numbers read (../stage413/read34.txt): contrastive .54/.66, .53/.70, .53/.69; autoencoder look-alikes seed 6 -.01/-.01 (error .0162, plain patterns .0092: not trained out); lead +.548 [.501, .594]; seven others .862 against .853. Rule 17 MET 3 of 3 (../stage413/cca34.txt). U2/U3 packing had taken a wrong column (own check stopped it), fixed 15:05.
- 15:07 BENDS part W read (bends/inside_W.txt): w1 FAILS (2 of 4), w2 FAILS (0 of 4), w3 HOLDS. The inside loses the spot too and reads less than the code.
- 15:10 attempt 33 closed (../stage413/close33.txt): rule 2 MET; rule 4 met with the mean of both scans (largest fall .044), not scan by scan (ventricle, FLAIR, seed 7: .058).
- 15:46 attempt 34, stronger autoencoders (1e-3 still, seed 6): BOTH BROKE DOWN (error jumped: 512 at ~23,100 steps .0094 -> .029, 128 before 18,000 .0100 -> .026). Rule 18 (../stage413/RULES_attempt34d.md, frozen 15:51): go on from 22,000 and 16,000 at 3e-4 (run34r.sh). Started 15:52.
- 15:54 BENDS parts U2 and U3 read (bends/U2_result.txt, U3_result.txt): u5 HOLDS, u6 FAILS (gone with the gentler adjustment), u7 HOLDS, u8 HOLDS (fine-detail codes .037 LESS bias with the gentler one); u9 and u10 HOLD 3 of 3 for 512 and 128 numbers. Autoencoders single copies, not trained out; second round with the stronger ones.
- 16:02 attempt 34, stronger autoencoders read at the good steps before the jump (../stage413/strong34_first.txt): 512 numbers .44/.74 at 22,000: lead of contrastive +.106 [.057, .159], NO LEAD SHOWN (.15 needed); 128 numbers .02/.77 at 16,000: contrastive LEADS +.522 in the weaker scan, but from FLAIR the autoencoder reads more (.77 against .66). The ordinary autoencoders' zeros were a matter of training. u9/u10 hold only against the ordinary ones until the second round.

**29 Dec 16:34 GMT, attempt 34, one more copy.** 128 numbers, seed 6, ended by rule 18 at step 28,000 (error .0093, plain patterns .0092). Spot at its best good step (26,000): T1 .04, FLAIR .75. Contrastive's weaker scan +.498/+.493/+.486 ahead, by T1 only; from FLAIR it is .05 to .09 behind. So seed 7 was started (run34x.sh, RULES_attempt34x.md), saved on /data.

**29 Dec 16:51 GMT, part U3, second round (stronger autoencoders in).** 512 numbers: u9 FAILS 0 of 3, u10 CAN'T TELL (strong 6: .15 wrong links at the spot). 128 numbers: u9 FAILS 0 of 3 (T1: less bias by .029 to .032 usual, .017 to .023 gentler; FLAIR: +.009 to +.013 usual, -.015 to -.013 gentler), u10 CAN'T TELL (.20). Replaces the first round. bends/U3_result_round2.txt.
**Rule 19** (autoencoder that draws the other scan, 128 numbers, seed 6) started 16:47:02 GMT; first check (factor 1.5 after 300 steps) failed and was replaced with the coordinator's consent before the run, see stage413/RULES_attempt34e.md.

**29 Dec 16:52 GMT, seed 7 (stronger autoencoder, 128 numbers) killed and started again.** The PC ran out of memory at 16:46:06 GMT and the kernel stopped it at step 10,450; a check program of mine held 7 GB then. Nothing of it was read. Started again from the beginning, same recipe; the stopped piece is kept as ..._killed1645 on /data.

**29 Dec 18:21 GMT, part U4 (both scans side by side, described).** Stronger autoencoder reads the spot as well as contrastive (.73/.71 against .72-.74/.71-.73). Bias, usual: contrastive less by .048-.051 (512), .016-.018 (128); gentler: +.009 to +.012 (512, intervals include 0), +.008 to +.011 more (128). bends/U4_result.txt.
**Trainings ended** 17:49:49 (rule 19, step 28,000) and 17:55:14 GMT (seed 7, step 30,000, error .00874, below the plain patterns' .0092). GPU: about 34.0 h in all, 6.3 of 8 h for the comparison.

**29 Dec 18:40 GMT, attempt 34, last networks.** Seed 7 (stronger, 128): best step 16,000, T1 -.01, FLAIR .78; contrastive's weaker scan +.53 to +.54, LEADS 3 of 3; FLAIR behind by .07 to .12. Rule 19 (draws the other scan): best T1 .05, FLAIR .01; contrastive +.51 to +.52, 3 of 3: 'only contrastive keeps the spot in both scans, also against an autoencoder that must draw the other scan'. stage413/strong34x_*.txt.
**Part AB (ADNI, autoencoder at its lowest rebuilding error).** ab1 HOLDS, ab2 HOLDS (2 mm 3 of 3, 1 mm 6 of 6). Against the tuned autoencoder at step 40,000 the 8 mm layer is level (+.006). bends/back/best_step.txt.

**29 Dec 19:04 GMT, last networks in U3 and U4.** Verdicts unchanged: u9 FAILS 0 of 3 (512 and 128), u10 CAN'T TELL. 128 numbers, contrastive less bias than the best autoencoder: T1 +.026 to +.029 usual, +.017 to +.023 gentler; FLAIR +.001 to +.005 and -.015 to -.013; both scans against seed 7 .005 to .008 less (usual), .006 to .009 more (gentler). Rule 19's network: error .0228, 128 plain patterns .0229, 512 .0207 (stage413/read_last.log). bends/U3_result_final.txt, U4_result.txt. GPU about 34.0 h; nothing running.

**29 Dec 19:10 GMT, confirmation in the newly drawn people, 128 numbers.** Contrastive's weaker scan at least .15 above, 3 of 3: MET against strong 6 (+.508 to +.517), strong 7 (+.510 to +.518) and rule 19's network (+.508 to +.517), lowest interval end .454. stage413/fresh128.txt.
