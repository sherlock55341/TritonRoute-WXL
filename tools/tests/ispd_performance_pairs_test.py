"""Check minimum sample counts before pooling repetitions from different runs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ispd_compare import performance_report


class BatchSizeTest(unittest.TestCase):
    def report(self, short=None, slower=False):
        paths = [Path(name) for name in ("noise", "candidate", "repeat-noise", "repeat-candidate")]
        args = SimpleNamespace(noise=paths[0], batch=[paths[1]], replicate=[paths[2:]],
                               minimum_pairs=9)

        def load(path, experiment):
            count = 2 if path == short else 9
            pairs = []
            for i in range(count):
                pair = {"order": "BA" if i % 2 else "AB"}
                for side in "AB":
                    time = 2 if slower and experiment == "AB" and side == "B" else 1
                    pair[side] = {"elapsed_ns": time, "peak_rss_kib": 1,
                                  "result": str(path / f"{i}-{side}")}
                pairs.append(pair)
            return {}, experiment, pairs

        with patch("ispd_compare.read_batch", side_effect=load):
            return performance_report(args)

    def test_each_batch_must_meet_minimum(self):
        for name in ("noise", "candidate", "repeat-noise", "repeat-candidate"):
            with self.subTest(short=name):
                path = Path(name)
                report = self.report(short=path)
                self.assertEqual(report["verdict"], "unverified")
                self.assertEqual(report["insufficient_batches"], {str(path.resolve()): 2})

    def test_complete_batches_pass(self):
        self.assertEqual(self.report()["verdict"], "passed")

    def test_confirmed_slowdown_remains_failed(self):
        self.assertEqual(self.report(short=Path("repeat-noise"), slower=True)["verdict"], "failed")


if __name__ == "__main__":
    unittest.main()
