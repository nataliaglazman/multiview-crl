"""score346.py on made-up people and measures (trial of job_s346.sh on the PC only): stage 336's stand-ins, 190 people with measures, 90 new."""
import sys

if sys.argv[1] == "read":
    import trial336  # noqa: F401

import few as F
import score338 as S
import score346 as T

F.SIZES = (25, 50, 100, 150, 190)
F.one_run.__defaults__ = (F.SIZES, 3, True)
F.one_set.__defaults__ = (F.SIZES,)
S.FIT_PEOPLE = (190, 90)
T.EXPECTED_MEASURES = 9
if __name__ == "__main__":
    T.main()
