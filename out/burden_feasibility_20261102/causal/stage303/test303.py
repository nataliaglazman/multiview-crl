"""Made-up people and codes only. Run: python test303.py (about a minute)."""

import sys
import unittest
from pathlib import Path

import numpy as np

import_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(import_dir))
import cost303 as C  # noqa: E402

sys.path[:0] = [str(C.CAUSAL / "stage298"), str(C.CAUSAL / "stage283")]
import score298  # noqa: E402  stage 298's own code, to compare with


def people(n=1000, seed=5):
    """Seven made-up factors in a chain, so the last one can be partly told from the others."""
    r = np.random.default_rng(seed)
    z = r.standard_normal((n, 7))
    for k in range(1, 7):
        z[:, k] = 0.6 * z[:, k - 1] + 0.8 * z[:, k]
    return z


def blurred(z, columns, units, r, noise=0.05):
    """A made-up code: some of the factors, mixed into `units` numbers, with a little noise."""
    x = (z - z.mean(axis=0)) / z.std(axis=0)
    x = x[:, columns] @ r.standard_normal((len(columns), units))
    return x / x.std() + noise * r.standard_normal((len(z), units))


class Test303(unittest.TestCase):
    def test_same_studies_as_stage_298(self):
        z = np.random.default_rng(1).standard_normal((1000, 8))
        folds = C.folds_for(1000)
        for seed in (0, 7, 99):
            mine, theirs = C.studies(z, seed, 3), score298.paired_task(z, seed, folds)
            for key in C.CONDITIONS:
                for a, b in zip((mine[key]["w"], mine[key]["a"], mine[key]["y"]), theirs[key]):
                    np.testing.assert_array_equal(a, b)

    def test_same_estimate_as_stage_298(self):
        z, folds = people(), C.folds_for(1000)
        s = C.studies(z, 3, C.J)["on"]
        x = np.c_[s["w"], z[:, [C.J]], blurred(z, range(6), 8, np.random.default_rng(2))]
        for own in (3, 4):
            self.assertEqual(C.fit(s, x, folds, own), score298.fit(s["a"], s["y"], x, folds, own))
        self.assertEqual(C.fit(s, None, folds, 0), score298.fit(s["a"], s["y"], None, folds, 0))

    def test_on_and_off(self):
        z = people()
        ok, worst, smallest = C.check_studies(z)
        self.assertTrue(ok, worst)
        self.assertGreater(smallest, 0.1)
        for seed in range(5):  # off is blind to who has which value of the last factor, apart from the common scale
            s = C.studies(z, seed, C.J)
            q = s["off"]["index"] - (s["off"]["w"][:, 0] + s["off"]["w"][:, 1]) / np.sqrt(3.2)
            six = np.c_[np.ones(1000), z[:, :6]]
            self.assertLess(np.abs(q - six @ np.linalg.lstsq(six, q, rcond=None)[0]).max(), 1e-9)

    def test_draws(self):
        """The weights give what taking the rows and columns one by one gives."""
        ten, fifteen, tasks = C.draws()
        r = np.random.default_rng(0)
        a, b, k, u = r.standard_normal((10, 100)), r.standard_normal((15, 100)), r.standard_normal(100), r.standard_normal(10)
        rng, slow = np.random.default_rng(303), []
        for _ in range(500):
            i, j, t = (rng.integers(n, size=n) for n in (10, 15, 100))
            slow.append((a[np.ix_(i, t)].mean() - b[np.ix_(j, t)].mean(), k[t].mean() * u[i].mean()))
        fast = ((ten @ a) * tasks).sum(1) - ((fifteen @ b) * tasks).sum(1), (tasks @ k) * (ten @ u)
        np.testing.assert_allclose(np.array(slow).T, np.array(fast)[:, :500], atol=1e-12)

    def test_rows(self):
        z, r = people(), np.random.default_rng(3)
        codes = {("s1_c8", 6, "T1"): blurred(z, range(6), 8, r), ("main_c8", 6, "T1"): blurred(z, range(7), 8, r)}
        rows = C.code_rows(z, codes, C.folds_for(1000), 0, C.J)
        self.assertEqual([x[:5] for x in rows], [(c, g, *k) for c in C.CONDITIONS for g in (0, 1) for k in codes])
        s = C.studies(z, 0, C.J)["off"]
        by_hand = C.estimate_ate(s["a"], s["y"], np.c_[s["w"], z[:, 6], codes["main_c8", 6, "T1"]], C.folds_for(1000), learner="rbf", clip=0.025, seed=0, tabular_width=4)
        self.assertEqual(rows[-1][6], by_hand["ate"] - 1)

    def world(self, cost, links=0.7, given=0.0, price=0.10):
        """Made-up errors: codes that lost the factor cost `cost` more when it drives the study, and `given` more once it is supplied."""
        r, e, u = np.random.default_rng(4), {}, {}
        study = r.normal(0, 0.05, 100)
        for g, (_, _, seeds) in C.GROUPS.items():
            for v in C.SCANS:
                lost = g[:2] == "s1"
                base = 0.06 + r.normal(0, 0.005, (len(seeds), 1)) + study
                u[g, v] = np.full(len(seeds), links if lost else 0.15) + r.normal(0, 0.01, len(seeds))
                for c in C.CONDITIONS:
                    for k in (0, 1):
                        extra = 0 if c == "off" else (given if k else cost) if lost else 0 if k else 0.15 * price
                        e[c, k, g, v] = base + extra + r.normal(0, 0.003, (len(seeds), 100))
        return C.judge(C.contrasts(e, u, 0.65 * price + r.normal(0, 0.01, 100), 0.65))

    def test_verdicts(self):
        v = self.world(0.07)
        self.assertEqual((v["R1"], v["R2"], v["R3"], v["verdict"]), (True, True, True, "The cost rule holds"))
        v = self.world(0.14)
        self.assertEqual((v["R2 words"]["T1"], v["verdict"]), ("costs more than the rule", "It costs, but not by the rule"))
        v = self.world(0.045)
        self.assertEqual((v["R2 words"]["FLAIR"], v["verdict"]), ("costs less than the rule", "It costs, but not by the rule"))
        self.assertEqual(self.world(0.09)["R2 words"]["T1"], "unresolved")
        self.assertEqual(self.world(0.015)["verdict"], "No clear cost")
        self.assertEqual(self.world(0.10, given=0.03)["verdict"], "Unresolved")

    def test_whole_path(self):
        """Codes that lost the last factor cost by the rule; codes that kept it do not. 40 studies, two codes of each kind."""
        z, folds, r = people(), C.folds_for(1000), np.random.default_rng(6)
        codes = {(g, s, "T1"): blurred(z, c, 8, r) for g, c in (("lost", range(6)), ("kept", range(7))) for s in (0, 1)}
        x = {}
        for t in range(40):
            for *k, _, error, _ in C.code_rows(z, codes, folds, t, C.J) + C.control_rows(z, folds, t, C.J):
                x.setdefault(tuple(k), []).append(error)
        m = {k: np.mean(v) for k, v in x.items()}
        mean = lambda c, g, k: np.mean([m[c, g, k, s, "T1"] for s in (0, 1)])
        gone = lambda k: mean("on", 0, k) - mean("on", 1, k) - mean("off", 0, k) + mean("off", 1, k)
        share = 1 - C.reader(z[:, :6], z[:, [6]])[0]
        price = (m["on", "six"] - m["on", "seven"] - m["off", "six"] + m["off", "seven"]) / share
        u = {k: np.mean([1 - C.reader(codes[k, s, "T1"], z)[6] for s in (0, 1)]) for k in ("lost", "kept")}
        d = [mean("on", k, "lost") - mean("on", k, "kept") - mean("off", k, "lost") + mean("off", k, "kept") for k in (0, 1)]
        print(f"\n  made-up codes, 40 studies: lost U {u['lost']:.2f}, C {gone('lost'):.4f}, rule {price * u['lost']:.4f}; kept U {u['kept']:.2f}, C {gone('kept'):.4f}, rule {price * u['kept']:.4f}; D {d[0]:.4f}, given {d[1]:+.4f}")
        self.assertGreater(d[0], 0.03)
        self.assertLess(abs(d[1]), 0.01)
        self.assertLess(abs(gone("lost") - price * u["lost"]), 0.02)
        self.assertLess(abs(gone("kept") - price * u["kept"]), 0.02)


if __name__ == "__main__":
    unittest.main()
