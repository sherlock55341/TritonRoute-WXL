"""Linux router child accounting and cleanup tests. Run directly with Python."""
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ispd_run


class RouterLimitsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_peak_between_samples(self):
        command = [sys.executable, '-c', 'buffer = bytearray(64 * 1024 * 1024)']
        with patch.object(ispd_run, 'live_peak_kib', return_value=0):
            result = ispd_run.run_router(command, self.directory, 10, 32768)
        self.assertEqual(result['exit_code'], 0)
        self.assertGreater(result['peak_rss_kib'], 32768)
        self.assertIn('lifetime peak RSS', result['error'])

    def test_deadline_includes_launch(self):
        spawn = ispd_run.subprocess.Popen

        def slow_launch(*args, **kwargs):
            child = spawn(*args, **kwargs)
            time.sleep(0.1)
            return child

        with patch.object(ispd_run.subprocess, 'Popen', slow_launch):
            result = ispd_run.run_router(['/bin/true'], self.directory, 0.05)
        self.assertEqual(result['exit_code'], 0)
        self.assertIn('seconds', result['error'])

    def test_sigterm_during_launch_reaps_child(self):
        spawn = ispd_run.subprocess.Popen
        children = []

        def interrupted_launch(*args, **kwargs):
            child = spawn(*args, **kwargs)
            children.append(child.pid)
            os.kill(os.getpid(), signal.SIGTERM)
            return child

        with patch.object(ispd_run.subprocess, 'Popen', interrupted_launch):
            result = ispd_run.run_router(['/bin/sleep', '30'], self.directory, 0)
        self.assertEqual(result['error'], 'runner received SIGTERM')
        self.assertEqual(result['exit_code'], -signal.SIGKILL)
        with self.assertRaises(ChildProcessError):
            os.waitpid(children[0], os.WNOHANG)


if __name__ == '__main__':
    unittest.main()
