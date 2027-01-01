# Stage 420: who has to answer the small matches? (2 mm, whole brain)

Claimed 28 Dec 2026 21:33 GMT. Rules written and frozen before any training or reading of this stage; the time is in `frozen_at.txt`.
**Approved:** Natalia, 28 Dec 2026 21:37:34 GMT, chose "Run the checks" on the card "Check whether the gain really comes from matching T1 with FLAIR?". Beside it: "Small matches answered by the own scan instead, in the contrastive network and in the autoencoder, plus a style check. Up to 9 GPU hours at 2 mm, then jobs without a GPU." Not covered: 1 mm, more seeds, other settings, simulated brains, a second try after a result.

## Question

Stage 415's codes, which must answer 256 small matches with the OTHER scan's 8 mm layer, read .311 against .266 (one match) and .247 (autoencoder). Does that need the T1-FLAIR pairing, or does any local match do it? Does the edge over the autoencoder stand when the autoencoder gets local matches too? And does the pairing keep out what only one scan shows?

## A and B, the training (seeds 42, 1, 2; 20,000 steps)

- **A, own-scan answers:** stage 415's job with one change: T1's code asks for T1's own box, FLAIR's code for FLAIR's. The answers come from a second look: the same unmoved scan, moved again by its own random shift and turn, through the first two convolutions. The usual T1-FLAIR match of the code stays at weight 1, the small matches at weight 4, the heads' random start is stage 415's.
- **B, autoencoder with own-scan matches:** stage 344's job with the small matches of A.
- **B's weight.** The two main losses are not on one scale, so a weight of 4 would not mean the same. What is held equal is the small matches' part of the training signal: the size of their gradient at the code over that of the main loss. First it is measured in stage 415's own run of the same seed (its ten saved networks, 20 batches each, mean of logs). B's weight is then set at step 1, and corrected every 50 steps, so that the ratio stays at that one number. (The brief said one fixed weight. A fixed one would match only on average over a run, and could be fitted only on an autoencoder that never had the matches. The share is fixed before the training; the weight follows from it.)
- If the share is large, B is mostly a network of small matches. That is what equal help means here; the share is reported.
- **Time.** All graphics cards together at most 9 hours: 4,500 s for each run of A, 900 s for C, the rest in equal parts for B. After A, the watcher works out B's time from A's seconds a step. If three runs of B with a second look don't fit, B's answers come from the same look as the code (stage 415's way), and that is a limit: the shared move and noise then help B's matches.

## Reading

As in stage 415: 253 FreeSurfer measures, four kinds counting alike, codes of both scans at step 20,000, the paper's reader, 982 people in five folds, scored on the 272 people that no network trained on; 95% interval over people and seeds. Stage 415's codes are m, A's a, B's b.

**Question 1, the pairing.** m minus a.
- THE PAIRING MATTERS: at least .015, interval above 0, all three pairs ahead.
- SMALL MATCHES HELP WHICHEVER SCAN ANSWERS: the whole interval within .015 of zero.
- THE OWN SCAN'S ANSWERS READ BETTER: at most -.015, interval below 0, all three pairs behind.
- CAN'T TELL otherwise. (Stage 415's interval was .021 wide. With a true difference of 0, the second word comes out only in somewhat more than half of such tests.)

**Question 2, the edge.** m minus b.
- THE EDGE STANDS: at least .03, interval above 0, all three pairs ahead.
- THE EDGE DOES NOT STAND: at most .015.
- CAN'T TELL otherwise.

"The edge stands" is about contrastive learning across scans with local matches, against rebuilding with own-scan local matches. It does not say which of the two differences does it; a against b helps there and is described.

## C, what only one scan shows (described, with words fixed here)

**C1, no scan changed.** Each code is turned into its 64 strongest directions (columns scaled, learned on the 1,121 training people), each direction made equally large. Each is predicted by ridge once from features of the OTHER scan and once from features of the SAME scan, fitted on the 710 training people with measures, scored on the 272. The features are the same for all codes: public SimCLR (stage 384's S, full length; leads) and a random ResEnc-L (its U). Reported: the mean of each over directions and scans, and the ratio other / same.
- Word for m against each other code: LESS (of what the other scan doesn't show) if m's ratio is higher by at least .05, interval above 0, all three pairs; MORE the other way round; ABOUT THE SAME if the interval lies within .05; else CAN'T TELL.
- Tried on made-up data (`design/look420.py`): codes without own-scan content get .98 to 1.02, also when half of a code is learned by heart. The ratio falls as the own-scan share rises (to between .21 and .73 at a share of .35 to .56). It also falls in the world where a squeeze that keeps T1's own patterns fooled stage 412's older check: that squeeze gets -.60 there, two matched numbers a box .99. A share under .1 moves it by .01 to .18, so small shares can go unseen. Between two codes that both hold much of their own, or read little at all, the order can be wrong.
- **It says "what the other scan doesn't show", not "style".** Real anatomy that only one scan shows counts too. What neither set of features holds is not seen at all.

**C2, scans changed on purpose** (one short GPU job, no training; networks of stages 333, 344, 415, A, B, and the untrained start). *Moved:* each scan by its own random shift (up to 3 mm) and turn (up to 3 degrees). *Curve:* each scan's brightness by its own random curve (power .74 to 1.35 between the scan's .5th and 99.5th percentile, then scaled as the bank's scans).
- How well the change is read from that scan's code (six numbers; one number), by the paper's reader on the same people. Words as above, with .05 in this R2.
- How far the code moves: squared distance over the mean squared distance between two people, each number scaled alike.
- How much of the reading of the 253 measures is lost when the scored people's scans are changed.
- Limits: all networks were trained with such moves, and the autoencoder rebuilds the unmoved scan, so all are taught to ignore them. No network saw the curve in training, so it also tests plain robustness. Say "ignores a change that the other scan can't show".

## D, what each code adds to the other (described)

m and s (one match, stage 333) side by side, against two copies of m and against two copies of s, seeds paired 42-1, 1-2, 2-42. **It cannot show that m holds more:** a code that is only easier to read would add to s as well. It can show whether s holds something that m lacks.

D and C1 for stages 333, 344 and 415 need saved files only and are read first. They change nothing in A, B or the words above.

Also described: each scan alone, kinds of measures, own parts, bias left (stage 406's test).

## Gates (if one fails, nothing is read)

- **P, in each training job:** weight 0 for 500 steps gives the partner's own printed losses within .005 or 2% (stage 333's for A, stage 344's for B, its rebuilding loss too).
- **S, for B:** the ten networks' losses, computed again, are those logged in stage 415's training within a factor of e^.3 on average.
- **T:** settings equal the partner's but for the small matches; 11 evaluations; finite; same start.
- **R1** people and codes as named; **R2** stage 415's reading of seed 42 comes out again within .0001; **R3** finite; **B1** its bias within .0005. **E3** (C2) every unchanged code comes out again within .001 of a number's spread; **E5** the rebuilt starts give the trainers' logged matching.
- `recount420.py` counts the answers again without sharing code.

## Plain explanations, named before the results

1. In A, T1's answers train T1's early layers with T1 alone; in stage 415 both scans train both. A difference may come from there and not from the code.
2. A's second look costs an extra pass, and both looks share the scan's own noise, which makes its matches easier.
3. In B, contrastive learning is part of the training. It is no longer an autoencoder in the plain sense.
4. The same 272 people have judged many stages.
5. FreeSurfer reads T1. A code that keeps more of T1's own content can read these measures better without being cleaner. So question 1 is about reading and C about cleanness, and the two can disagree.

**Expected.** A reads about as well as stage 415 (the project's assistant's made-up data), with a lower C1 ratio.
