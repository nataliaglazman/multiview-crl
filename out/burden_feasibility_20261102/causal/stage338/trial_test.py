"""test338.py on made-up people and measures (trial of job_test338.sh on the PC only)."""
import trial338  # noqa: F401  (the smaller sizes, and the made-up table when reading)

import test338 as T

T.FOLDS_NEW = (0, 25, "all")
if __name__ == "__main__":
    T.main()
