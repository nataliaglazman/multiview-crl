# Stage 496: does a contrastive T1-FLAIR head on a large public model also leave out shared content, and does the new recipe bring it back? And does scan size, or the exact formula, change what the formula's graphs say?

Written 31 Dec 2026, before any head was trained on real features. Frozen: `frozen_at.txt`, `frozen.sha256`. **Nothing is sent before Natalia says yes to that question.**

**Asked for by Natalia, 31 Dec 2026.** "Have we also tried running a foundation model with a contrastive projection head?"; "Sure let's do both" (run the formula comparison, prepare this test); 15:51 GMT, about the formula: "Is this for 2mm or 1mm? That might change the result also."

## Why

- The draft's last open question: whether omissions of the same kind persist at the scale of large models. Reviewers can ask whether a lost brain detail is only a matter of a small network and few scans.
- Stage 256 (17 Dec) trained small contrastive heads for 256 brain boxes on such a model. No head for the whole brain, no agreement in today's measure, no graph and no new recipe has been tried on it.
- Stage 495 compares the formula and the new network at 2 mm. At 1 mm there is no new network, but there are the formula's numbers (stage 493) and our usual network.
- Stage 495's answer, known when these rules were written: "can't tell whether the better graph takes the network" (the network's code minus the formula +.033 [-.000, +.067]). Its formula was a stand-in, fitted on 783 of the 1,121 training people, and T1 and FLAIR agreed more in it than in the network (.548 against .514; .669 against .641). At exactly equal agreement (described there, no words) the network led by +.016 [-.016, +.048] and +.029 [-.008, +.066]. The exact formula's numbers are on the cluster, so this job can compare like with like.

## The model

OpenMind's SimCLR (ResEnc-L), trained on 114,000 head scans, no ADNI found in them; frozen. Its saved features (stage 384): both scans at **1 mm**, 128 channels at 4 mm averaged in 256 boxes, 32,768 numbers a scan, for all 1,552 people. It is the public encoder of the draft's limitations (R2 .41 with all its numbers).

## What is trained: heads only, 512 numbers a scan

- A head is one straight line from the features to 512 numbers for each scan type. Training people: the study's 1,121; a tenth of them (112) is held back and only decides when to stop (lowest loss, at most 10,000 steps, 1,000 without a gain). No label. Copies 42, 1, 2.
- **C, contrastive head:** the study's contrastive loss (temperature .1, both directions). Twenty-four settings (batch 32 or 256; step size .0003, .001, .003 or .01; the lines left alone or shrunk at every step, weakly or strongly) are tried once with copy 42, and the lowest held-back loss is used for all heads: the plain head gets its best chance.
- **R and A, the new recipe on the same head:** the same loss, and both codes must also say numbers through one shared layer (weight 4, as in stages 476 and 481). The numbers: mixtures of the model's own features that the T1-FLAIR pairs of the training people choose, as loud as the two scans agree on them (stage 476's way), turned down further until they agree as well as C's code among the 159 people who are neither trained on nor scored (stage 481's rule). **R** is that head's code, **A** what its layer says.
- One processor job, about half an hour, no graphics card.

## Compared with (all at 1 mm, saved)

- **P:** the model's own features cut to 512 numbers, no head (stage 384). **u:** our usual contrastive network, three copies (stage 276).
- **D:** the formula on the 1 mm scan. **B:** the formula on the same scan averaged to 2 mm (stage 493's sets D and A). Neither has a network.
- **F:** the numbers that R's layer is asked for, by formula (described).

- **At 2 mm (question 5):** **n** and **s**, the new network's code and answers, three copies (stages 481 and 487); **c**, our usual network (stage 333); **E**, the exact formula as the network was asked to say it (stage 481: 1,121 training people, 292 numbers, agreement .645); **N**, the exact formula turned down until T1 and FLAIR agree as well as in n (nearest on a grid of .05, chosen by agreement alone).

## Tests, all in the 272 people that nothing was trained on

Agreement (how well one scan type's numbers are guessed from the other's); reading (R2 of 253 FreeSurfer measures, the four families alike, both scans); graphs with known links (stage 331's test as in stages 489 to 495). 95% intervals from people and copies.

1. **(main) Does the plain head leave out shared content? A minus C, reading.** Both agree equally well, so what A reads more is content that both scans share and C leaves out. LEAVES OUT SHARED CONTENT: at least +.015 and the interval above 0, **and the interval above 0 from FLAIR alone too**: FreeSurfer's measures are made from T1, so what FLAIR tells about them must be in both scans, while a gain from T1 could be T1's own (Natalia's point, 31 Dec, 16:31). NOT SHOWN: the interval's upper end below +.015. Otherwise CAN'T TELL. NOT COMPARABLE if A agrees more than .03 less than C.
2. **What does the plain head cost against the features themselves? C minus P, reading.** COSTS: at most -.015 and the interval below 0. KEEPS: the interval's lower end above -.015. Otherwise CAN'T TELL. (A cost alone is no failure: part of it is what only one scan shows.)
3. **Graphs: A minus C, and R minus C.** BETTER GRAPH: at least +.05 and the interval above 0. WORSE GRAPH: the same the other way. Otherwise NO CLEAR DIFFERENCE.
4. **Scan size (Natalia's question), graphs without a network: D minus u, and D minus B.** The same words.

5. **2 mm, does the better graph take the network? n minus N, and s minus E, graphs.** Stage 495's words: NEEDS THE NETWORK: at least +.05 and the interval above 0. FORMULA DOES AS WELL: the interval's upper end below +.05. Otherwise CAN'T TELL. This replaces the stand-in's numbers in the paper whatever it says; both are reported.

**In one line:** 1 LEAVES OUT SHARED CONTENT: "on the large model too, the contrastive head leaves out content that both scans share, and the recipe brings it back", with "in the graphs too" if A or R is BETTER GRAPH, else "not shown for graphs". 1 NOT SHOWN: "on the large model, it is not shown that the contrastive head leaves out shared content". Otherwise "can't tell".

**Described only:** one scan type alone; own parts and links by measure; C against our usual network; F, R and P beside the rest.

## Gates. If one fails, nothing is read until it is explained.

1. Known scores come back: reading of P (.366), u copy 42 (.276), D (.318) and B (.310), agreement of u copy 42, D and B (.644, .651, .648), all within .005; F1 of u's three copies (.656, .589, .620) within .01; the same for n, s and c at 2 mm (stage 491's numbers) and for E's agreement and reading (.645, .308); measured values .934 within .001.
2. Features given to other people: F1 at most .10.
3. A second program: copy 42's codes from the features and the saved lines; the numbers to say fitted again by other routines; s and N made again; agreement, readings and F1 of every version by other readers and another PC (within .003); the same words.
4. Nothing that leaves the cluster holds a row a person or a subject ID.

## Limits known now

- A straight line on frozen features. Training the model itself with this loss is another question.
- C may leave content out because of its loss, or because 1,009 people are few for that loss. This stage can't tell which; both would be the same problem for a user of such a head.
- The heads see each scan as it is; our networks also saw it moved by up to 3 mm and 3 degrees.
- With a straight line on the same features, the recipe's answers can equal the formula's numbers (F). So this shows what the loss leaves out and what asking for more brings back, not that training is needed for it.
- The model's features were averaged in boxes of about 21 mm: finer detail is lost before any head.
- The same 272 people have judged many stages.

## Expected (mine)

1: LEAVES OUT SHARED CONTENT 60%, CAN'T TELL 25%. 2: COSTS 75%. 3: A BETTER GRAPH 40%, R BETTER GRAPH 45%. 4: D minus u NO CLEAR DIFFERENCE 60%; D minus B NO CLEAR DIFFERENCE 85%. 5: n minus N FORMULA DOES AS WELL 45%, CAN'T TELL 50%; s minus E CAN'T TELL 60%.
