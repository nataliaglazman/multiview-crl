"""Tests for stage 259's job.sh with a stand-in for runai_warm.sh (no training): the chain's names, seeds and starts,
what a finished block, a failed block and a missing start do."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_n20k_abl_codebatch_predict1_c8_20k_a100"
D = "out/burden_feasibility_20261102"
WRAPPER = r"""#!/bin/bash
# stand-in for runai_warm.sh: records the call; a finished run is left alone, as the real one leaves it
cd "$(dirname "$0")/../.."
D=out/burden_feasibility_20261102
NAME=$1
echo "$NAME WARM=${WARM:-} THREADS=${THREADS:-} $*" >> $D/calls.txt
if grep -qE '^(TEST|DONE)' "$D/logs/$NAME.log" 2> /dev/null; then exit 0; fi
rm -rf "$D/runs/$NAME"
case " ${FAIL:-} " in *" $NAME "*) echo "Traceback (stand-in)" > "$D/logs/$NAME.log"; exit 1 ;; esac
mkdir -p "$D/runs/$NAME" && echo model > "$D/runs/$NAME/model.pt" && printf 'started\nDONE\n' > "$D/logs/$NAME.log"
"""


class Chain(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.d = self.tmp / D
        for sub in ("stage259/reference", "reference", "logs", "runs", "bank"):
            (self.d / sub).mkdir(parents=True)
        shutil.copy(HERE / "job.sh", self.d / "stage259" / "job.sh")
        (self.d / "runai_warm.sh").write_text(WRAPPER)
        for folder in ("stage259/reference", "reference"):
            (self.d / folder / "flags.txt").write_text("--flag 1\n")
        (self.d / "bank" / "READY.json").write_text("{}")
        for seed in (6, 7):
            (self.d / "runs" / f"{P}_s{seed}").mkdir()
            (self.d / "runs" / f"{P}_s{seed}" / "model.pt").write_text("model")
            (self.d / "logs" / f"{P}_s{seed}.log").write_bytes(b"\0\0old line\nstep 20000\nDONE\n")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def job(self, *seeds, **env):
        env = {**os.environ, "BANK": f"{D}/bank", **{k: str(v) for k, v in env.items()}}
        done = subprocess.run(["bash", str(self.d / "stage259" / "job.sh"), *map(str, seeds)], capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        calls = (self.d / "calls.txt").read_text().splitlines() if (self.d / "calls.txt").exists() else []
        return done.stdout, [call.split() for call in calls]

    def test_the_whole_chain(self):
        out, calls = self.job(6, 7)
        self.assertIn("stage 259 job ended: 2 of 2 seeds reached the last block", out)
        mine = [c for c in calls if c[0].endswith("_s6")]
        self.assertEqual([c[0] for c in mine], [f"{P}_to{end:03d}k_s6" for end in range(40, 201, 20)])
        self.assertEqual(len(calls), 18)
        for b, call in enumerate(mine, start=1):
            start = f"{P}_s6" if b == 1 else f"{P}_to{20 * b:03d}k_s6"
            self.assertEqual(call[1:3], ["WARM=stage259/warm.py", "THREADS=3"])
            self.assertEqual(call[4:7], [f"{D}/bank", "20000", "2000"])
            flags = " ".join(call[7:])
            self.assertIn("--pool tail --t1key t1_04 --code-batches 500 --code-neighbours 31 --residual --jitter 2 --rotate 3", flags)
            self.assertIn("--patch-weight 0 --content-units 8 --contrastive-loss-type infonce --predict-weight 1", flags)
            self.assertTrue(flags.endswith(f"--seed {6 + 1000 * b} --init-run {D}/runs/{start}/model.pt --carry-state"), flags)

    def test_a_failed_block_stops_its_seed_only_and_a_new_job_goes_on_from_it(self):
        out, calls = self.job(6, 7, FAIL=f"{P}_to080k_s6")
        self.assertIn("s6: FAILED in block 3: Traceback (stand-in)", out)
        self.assertIn("stage 259 job ended: 1 of 2 seeds reached the last block", out)
        self.assertEqual(sum(c[0].endswith("_s6") for c in calls), 3)
        self.assertEqual(sum(c[0].endswith("_s7") for c in calls), 9)
        (self.d / "calls.txt").unlink()
        out, calls = self.job(6, 7)
        self.assertIn("stage 259 job ended: 2 of 2 seeds reached the last block", out)
        self.assertEqual(len(calls), 18)  # the wrapper is asked for every block and leaves the finished ones alone
        self.assertTrue((self.d / "runs" / f"{P}_to200k_s6" / "model.pt").exists())

    def test_it_refuses_without_the_bank_the_reference_or_the_start(self):
        (self.d / "bank" / "READY.json").unlink()
        out, calls = self.job(6)
        self.assertIn("has no READY.json", out)
        self.assertEqual(calls, [])
        (self.d / "bank" / "READY.json").write_text("{}")
        (self.d / "stage259" / "reference" / "flags.txt").write_text("--flag 2\n")
        out, calls = self.job(6)
        self.assertIn("stage259/reference is not the recipe's reference folder", out)
        self.assertEqual(calls, [])
        (self.d / "stage259" / "reference" / "flags.txt").write_text("--flag 1\n")
        (self.d / "logs" / f"{P}_s6.log").write_text("step 19000\n")
        out, calls = self.job(6, 7)
        self.assertIn("s6: FAILED, stage 250's run is not finished here", out)
        self.assertEqual({c[0][-3:] for c in calls}, {"_s7"})

    def test_a_shortened_test_run_is_named_as_one(self):
        out, calls = self.job(6, STEPS=100, EVERY=50, BLOCKS=2)
        self.assertEqual([c[0] for c in calls], [f"{P}_to040k_s6_standin", f"{P}_to060k_s6_standin"])
        self.assertEqual(calls[0][5:7], ["100", "50"])


if __name__ == "__main__":
    unittest.main()
