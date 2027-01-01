"""Stage 457: the words of RULES.md on made-up numbers."""
import read457 as R

assert R.reading_word([.02, .01, .03], [.01, .02, .03]) == "OURS LEADS"
assert R.reading_word([.02, .01, .03], [-.001, .03, .03]) == "CAN'T TELL"
assert R.reading_word([-.02, -.03, -.01], [-.01, -.02, -.03]) == "AUTOENCODER LEADS"
assert R.reading_word([.005, -.002, .012], [.01, 0, .005]) == "ABOUT THE SAME" and R.reading_word([.01, .001, .019], [.01] * 3) == "CAN'T TELL"
up, no, down = R.lead([.02, .01, .03], [.02] * 3, .01), R.lead([.009, .005, .012], [.01] * 3, .01), R.lead([-.02, -.03, -.01], [-.02] * 3, .01)
assert (up, no, down, R.lead([.02, .01, .03], [.05, .02, -.01], .01)) == (1, 0, -1, 0)
assert [R.bias_word(x) for x in ([up, up], [up, no], [no, no], [up, down], [no, down], [down, down])] == ["OURS LEAVES LESS", "IN PART, OURS", "NO CLEAR DIFFERENCE", "NO CLEAR DIFFERENCE", "IN PART, AUTOENCODER", "AUTOENCODER LEAVES LESS"]
print("the words are right")
