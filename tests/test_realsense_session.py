"""Real OS locks, separate processes, no cameras."""
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from object_locator.realsense_session import CameraLease, CameraInUseError, CameraResetCooldownError


class SessionTests(unittest.TestCase):
    def test_process_exit_releases_only_its_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            source = str(Path(__file__).resolve().parents[1] / 'src')
            child = subprocess.Popen([sys.executable, '-c',
                'from pathlib import Path; import sys; from object_locator.realsense_session import CameraLease; '
                'lease=CameraLease("head", directory=Path(sys.argv[1])); lease.acquire(); print("ready", flush=True); sys.stdin.read()', folder],
                env={**os.environ, 'PYTHONPATH': source}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                self.assertTrue(select.select([child.stdout], [], [], 5)[0], 'child did not acquire lock')
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                other = CameraLease('wrist', directory=Path(folder))
                other.acquire()
                other.release()
                same = CameraLease('head', directory=Path(folder))
                with self.assertRaises(CameraInUseError):
                    same.acquire()
                child.kill()
                child.communicate(timeout=5)
                same.acquire()
                same.release()
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=5)

    def test_failed_reset_budget_survives_new_capture_process(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('object_locator.realsense_session.time.time', return_value=1000.):
                first = CameraLease('head', directory=Path(folder))
                first.acquire()
                first.before_reset()
                first.release()
            second = CameraLease('head', directory=Path(folder))
            second.acquire()
            try:
                with patch('object_locator.realsense_session.time.time', return_value=1059.):
                    with self.assertRaises(CameraResetCooldownError):
                        second.before_reset()
                with patch('object_locator.realsense_session.time.time', return_value=1060.):
                    second.before_reset()
            finally:
                second.release()

    def test_reset_requires_ownership(self):
        with self.assertRaisesRegex(RuntimeError, 'exclusive'):
            CameraLease('head').before_reset()


if __name__ == '__main__':
    unittest.main()
