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

    def test_unlimited_wait(self):
        result = ispd_run.run_router(['/bin/sleep', '0.02'], self.directory, 0)
        self.assertEqual(result['exit_code'], 0)
        self.assertNotIn('error', result)

    def test_timeout_while_running(self):
        result = ispd_run.run_router(['/bin/sleep', '30'], self.directory, 0.05)
        self.assertEqual(result['exit_code'], -signal.SIGKILL)
        self.assertEqual(result['error'], 'router exceeded 0.05 seconds')

    def test_live_rss_limit(self):
        with patch.object(ispd_run, 'live_peak_kib', side_effect=[100, 101]):
            result = ispd_run.run_router(['/bin/sleep', '30'], self.directory, 0, 100)
        self.assertEqual(result['exit_code'], -signal.SIGKILL)
        self.assertEqual(result['error'], 'router peak RSS 101 KiB exceeded 100 KiB')

    def test_sigterm_while_waiting(self):
        def terminate_runner(pid):
            # SIGTERM is blocked during monitoring and consumed by sigtimedwait.
            os.kill(os.getpid(), signal.SIGTERM)
            return 0

        previous = signal.getsignal(signal.SIGTERM)
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
        with patch.object(ispd_run, 'live_peak_kib', terminate_runner):
            result = ispd_run.run_router(['/bin/sleep', '30'], self.directory, 1, 100)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, set()), mask)
        self.assertEqual(result['exit_code'], -signal.SIGKILL)
        self.assertEqual(result['error'], 'runner received SIGTERM')

    def test_monitor_error_reaps_child(self):
        with patch.object(ispd_run, 'live_peak_kib', side_effect=OSError('status unavailable')) as peak:
            with self.assertRaisesRegex(OSError, 'status unavailable'):
                ispd_run.run_router(['/bin/sleep', '30'], self.directory, 1, 100)
        with self.assertRaises(ChildProcessError):
            os.waitpid(peak.call_args.args[0], os.WNOHANG)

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
