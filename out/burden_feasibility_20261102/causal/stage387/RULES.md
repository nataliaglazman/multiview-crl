=== JOB 1: RULES (drawn landscapes, same pictures, paired differently) ===
Question: does a contrastive network keep a faint factor because it needs it to tell scenes apart? Section 4.2 of the paper gives this reason and says it was not tested on its own.
Known before: stage 341 (all eight factors shared, 11 units, contrast x 0.05): disc and stripes each kept in 0 of 10 runs at 20,000 steps, 4 and 6 of 10 at 50,000. A small trial without rules (other drawing, 32 x 32, 3 runs per setting): the faint disc was missed when all eight factors were shared, and kept when only four were, with 11 units and with 7.
Set-up: stage 341's drawing, networks, loss, batches, optimiser and reader, unchanged, in a copy. Only two things differ between settings: which factors the two pictures of a scene share and, in one setting, the number of units.
- ALL-11: share all eight factors, 11 units (2 spare units = units minus shared factors minus 1).
- FOUR-11: share four factors, the faint one included, 11 units (6 spare).
- FOUR-7: share the same four, 7 units (2 spare).
Each setting is run twice, with the disc as the faint factor and with the stripes, at contrast x 0.05. The other factors are at full strength.
- Disc faint: shared are hill, house, disc, boat. For the second picture, the own parts of sun, tree, cloud and stripes are drawn anew and the graph is run forward again.
- Stripes faint: shared are sun, cloud, stripes, boat. The own parts of hill, house, tree and disc are drawn anew.
- The shared four always include all causes of the faint factor, so the second picture, taken alone, has exactly the same distribution as in ALL-11. The small drawing error of each look, contrast, brightness and noise stay as they are.
Ten runs per setting (seeds 1 to 10, the same in every setting), 50,000 steps, codes saved at 0, 2,000, 5,000, 10,000, 15,000, 20,000, 30,000, 40,000 and 50,000 steps. 60 runs.
Measured on 1,000 held-out scenes made in the same way:
- Held: R2 of each factor's own part from each look, each look scored against its OWN drawn values. Kept: at least .40 from both looks.
- First kept step: the first saved step from which on the faint factor is kept at every later saved step. "Never" ranks last.
- Right scene of 32 (average over random groups of 32) and the held-out loss.
- Bias at 20,000 and 50,000 steps: the own part of the faint factor alone drives treatment and outcome (true effect 1). Bias with nothing adjusted and with the code adjusted for, for each look.
Checks that must pass first:
1. ALL-11 repeats stage 341: at most 2 of 10 runs keep the faint factor at 20,000 steps, for the disc and for the stripes. If this fails, the test says nothing and stops there.
2. The second pictures look alike in every setting: means, spreads and links of the eight drawn factors in 20,000 scenes differ by less than .03, and a straight-line reader on the pixels cannot tell ALL's second pictures from FOUR's (area under the curve between .47 and .53 on held-out scenes).
3. In FOUR, the own parts of the redrawn factors do not agree between the two pictures (|r| below .05), and those of the shared ones do.
4. Labels can read the faint factor at x 0.05 (stage 341's labelled network: at least .63). Not run again.
Rule: "A faint factor is kept when it is needed" is shown if, for the disc AND for the stripes, both FOUR-11 and FOUR-7 keep the faint factor earlier than ALL-11: exact two-sided Mann-Whitney test on the first kept step, 10 against 10 runs, p below .01 in each of the four comparisons.
- FOUR-11 passes but FOUR-7 does not, for either factor: the reason may be spare room and not need. The paper then says that both are possible.
- Only one of the two factors passes: the paper says "for one of two factors" and names it.
- Otherwise: not shown. The paper says that we tested the reason and could not show it.
Numbers to quote whatever comes out: runs of 10 that keep the faint factor at 20,000 steps, the median R2, right scenes of 32, and the bias left, for all six settings. No other settings, strengths or steps after seeing the results. Anything else is called exploratory.
Cost: about 35 minutes on the graphics card, a few minutes to read. Stop at 60 minutes. Not while another job of the project uses the card.
=== END OF RULES FOR JOB 1 ===
