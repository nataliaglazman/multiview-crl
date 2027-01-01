"""Stage 400: the two words at their thresholds, and the paired drawing of copies."""
import numpy as np

import read400 as R

w1, w2 = R.word1, R.word2
G, B, N, C = "GAINS", "A BETTER WAY OF READING, NOT SOMETHING THAT TRAINING ADDED", "NO GAIN WORTH HAVING", "CAN'T TELL"
for gain, training, want in (((.02, .001, .04), (.1, .001, .2), G), ((.02, .001, .04), (.1, 0, .2), B), ((.0199, .001, .04), (.1, .05, .2), C), ((.02, 0, .04), (.1, .05, .2), C), ((.01, -.01, .0199), (.1, .05, .2), N),
                             ((.01, -.01, .02), (.1, .05, .2), C), ((-.05, -.06, -.04), (.1, .05, .2), N), ((.03, .01, .05), (-.1, -.2, -.05), B)):
    assert w1(gain, training) == want, (gain, training, want)
for share, gap, want in (((.7, .501, .9), .01, "MOSTLY THE WAY OF READING"), ((.7, .5, .9), .01, C), ((.3, .1, .499), .01, "MOSTLY THE LARGER NETWORK"), ((.3, .1, .5), .01, C), ((.7, .6, .8), 0, C)):
    assert w2(share, gap) == want, (share, gap, want)
r = np.random.default_rng(0)
x = r.normal(size=(3, 1001))
assert np.allclose(R.copies(x + .5) - R.copies(x), .5) and np.isclose(R.copies(x)[0], x[:, 0].mean()) and np.array_equal(R.copies(x[:1]), x[0])
# known scores through the whole rule: gain .03, training adds .05; the way of reading is 3/4 of the twin's lead
noise = r.normal(size=1001) * .002
value = {"4 mm, contrastive": .36, "last layer, contrastive": .33, "4 mm, untrained": .31, "SimCLR's random twin": .32, "last layer, untrained": .24, "4 mm largest, untrained": .30}
got = R.answers(lambda arm: value[arm] + noise * (1 + len(arm) / 50))
assert got["question 1"]["word"] == G and abs(got["question 1"]["gain"][0] - .03) < 1e-2 and got["question 2"]["word"] == "MOSTLY THE WAY OF READING"
print("WORDS PASS")
