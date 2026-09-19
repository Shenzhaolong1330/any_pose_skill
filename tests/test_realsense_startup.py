"""Mocked SDK only: camera initialization retries must release streams and keep calibration settings."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from object_locator.realsense_camera import RealSenseCamera
from object_locator.realsense_session import CameraLease


TIMEOUT = "xioctl(VIDIOC_S_CTRL) failed on option Contrast, value=50, errno=110 Last Error: Connection timed out"


class CameraStartupTests(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.sensor = Mock()
        self.sensor.get_depth_scale.return_value = .001
        self.sensor.supports.return_value = True
        self.sensor.get_option.return_value = 0.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.lease_dir = Path(folder.name)
        leases = patch('object_locator.realsense_camera.CameraLease',
                       side_effect=lambda serial: CameraLease(serial, directory=self.lease_dir))
        leases.start()
        self.addCleanup(leases.stop)
        self.pipelines, self.configs = [], []
        def pipeline():
            result = Mock()
            result.start.return_value.get_device.return_value.first_depth_sensor.return_value = self.sensor
            self.pipelines.append(result)
            return result
        def config():
            result = Mock()
            result.resolve.return_value.get_device.return_value.first_depth_sensor.return_value = self.sensor
            self.configs.append(result)
            return result
        self.sdk.pipeline.side_effect = pipeline
        self.sdk.config.side_effect = config
        self.patch = patch.dict(sys.modules, {"pyrealsense2": self.sdk})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def camera(self, **kwargs):
        return RealSenseCamera(serial_number="configured-head", visual_preset=4, **kwargs)

    def test_control_timeout_releases_without_nested_reopen(self):
        self.sensor.set_option.side_effect = RuntimeError(TIMEOUT)
        camera = self.camera()
        with patch("object_locator.realsense_camera.time.sleep") as sleep, redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'xioctl'):
                camera.start()
            sleep.assert_not_called()
        self.assertEqual(len(self.pipelines), 1)
        for pipeline, config in zip(self.pipelines, self.configs):
            pipeline.stop.assert_called_once()
            config.enable_device.assert_called_once_with("configured-head")
        self.pipelines[0].start.assert_not_called()
        self.assertEqual(self.sensor.set_option.call_count, 1)
        for call in self.sensor.set_option.call_args_list:
            self.assertEqual(call.args, (self.sdk.option.visual_preset, 4.))
        self.assertFalse(camera.started)
        self.assertIsNone(camera.profile)

    def test_failed_start_releases_ownership_for_next_process(self):
        self.sensor.set_option.side_effect = RuntimeError(TIMEOUT)
        camera = self.camera()
        with patch("object_locator.realsense_camera.time.sleep") as sleep, redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "xioctl"):
                camera.capture()
        sleep.assert_not_called()
        lease = CameraLease('configured-head', directory=self.lease_dir)
        lease.acquire()
        lease.release()
        self.assertEqual(len(self.pipelines), 1)
        for pipeline in self.pipelines:
            pipeline.stop.assert_called_once()
            pipeline.wait_for_frames.assert_not_called()
        self.assertFalse(camera.started)
        self.assertIsNone(camera.profile)
        self.assertIsNone(camera.depth_scale)

    def test_unsupported_preset_fails_without_retry_and_closes_stream(self):
        self.sensor.supports.return_value = False
        camera = self.camera()
        with patch("object_locator.realsense_camera.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "does not support"):
                camera.start()
            sleep.assert_not_called()
        self.assertEqual(len(self.pipelines), 1)
        self.pipelines[0].stop.assert_called_once()
        self.sensor.set_option.assert_not_called()

    def test_partially_failed_pipeline_start_is_cleaned_up(self):
        camera = self.camera()
        self.pipelines[0].start.side_effect = RuntimeError("invalid stream configuration")
        self.pipelines[0].stop.side_effect = RuntimeError("not started")
        with self.assertRaisesRegex(RuntimeError, "invalid stream configuration"):
            camera.start()
        self.assertEqual(len(self.pipelines), 1)
        self.pipelines[0].stop.assert_called_once()
        self.assertFalse(camera.started)

    def test_cleanup_failure_never_reopens_an_unreleased_stream(self):
        camera = self.camera()
        self.sensor.get_depth_scale.side_effect = RuntimeError(TIMEOUT)
        self.pipelines[0].stop.side_effect = RuntimeError("USB stop failed")
        with self.assertRaisesRegex(RuntimeError, "automatic reopen cancelled"):
            camera.start()
        self.assertEqual(len(self.pipelines), 1)

    def test_preset_is_applied_before_streaming_the_selected_camera(self):
        camera = self.camera()
        order = []
        profile = self.pipelines[0].start.return_value
        self.sensor.set_option.side_effect = lambda *a: order.append('preset')
        self.pipelines[0].start.side_effect = lambda c: order.append('start') or profile
        with camera:
            self.assertEqual(order, ['preset', 'start'])
            self.configs[0].enable_device.assert_called_once_with('configured-head')

    def test_reset_waits_full_interval_before_checking_reappearance(self):
        camera = self.camera(reset_wait_s=5.)
        camera._lease = CameraLease('configured-head', directory=self.lease_dir)
        camera._lease.acquire()
        self.addCleanup(camera.stop)
        device = Mock()
        device.get_info.return_value = "configured-head"
        events = []
        with patch.object(camera, "_find_reset_device", return_value=device), \
             patch.object(camera, "_serial_is_present", side_effect=lambda serial: events.append(("present", serial)) or True), \
             patch("object_locator.realsense_camera.time.sleep", side_effect=lambda seconds: events.append(("sleep", seconds))):
            camera._hardware_reset()
        device.hardware_reset.assert_called_once()
        self.assertEqual(events, [("sleep", 5.), ("present", "configured-head")])

    def test_reset_missing_camera_stops_before_starting_stream(self):
        camera = self.camera(reset_on_start=True)
        device = Mock()
        device.get_info.return_value = "configured-head"
        with patch.object(camera, "_find_reset_device", return_value=device), \
             patch.object(camera, "_serial_is_present", return_value=False), \
             patch("object_locator.realsense_camera.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "did not reappear"):
                camera.start()
        self.pipelines[0].start.assert_not_called()

    def test_preset_already_selected_does_not_issue_set_cur(self):
        self.sensor.get_option.return_value = 4.
        with self.camera():
            self.sensor.set_option.assert_not_called()
            self.pipelines[0].start.assert_called_once()

    def test_second_owner_cannot_start_or_reset_camera(self):
        with self.camera():
            second = self.camera(reset_on_start=True)
            with patch.object(second, '_hardware_reset') as reset:
                with self.assertRaisesRegex(RuntimeError, 'already in use'):
                    second.start()
                reset.assert_not_called()
                self.pipelines[1].start.assert_not_called()

    def test_stop_failure_is_reported_and_drops_handles_and_lease(self):
        camera = self.camera()
        camera.start()
        self.pipelines[0].stop.side_effect = RuntimeError('stop failed')
        with self.assertRaisesRegex(RuntimeError, 'stop failed'):
            camera.stop()
        self.assertIsNone(camera.pipeline)
        self.assertIsNone(camera._lease)
        self.assertFalse(camera.started)

    def test_frame_timeout_retries_but_uvc_error_does_not(self):
        camera = self.camera()
        pipeline = self.pipelines[0]
        pipeline.wait_for_frames.side_effect = [RuntimeError("Frame didn't arrive within 1000"), 'frame']
        with patch('object_locator.realsense_camera.time.sleep'):
            self.assertEqual(camera._wait_for_frames(timeout_ms=1000, retries=3), 'frame')
        self.assertEqual(pipeline.wait_for_frames.call_count, 2)
        pipeline.wait_for_frames.reset_mock(side_effect=True)
        pipeline.wait_for_frames.side_effect = RuntimeError('set_xu Protocol error')
        with self.assertRaisesRegex(RuntimeError, 'Protocol error'):
            camera._wait_for_frames(timeout_ms=1000, retries=3)
        pipeline.wait_for_frames.assert_called_once()

    def test_sigterm_handler_unwinds_capture_context(self):
        import signal
        from object_locator.cli import _terminate_capture_worker
        camera = self.camera()
        with self.assertRaises(SystemExit) as caught:
            with camera:
                _terminate_capture_worker(signal.SIGTERM, None)
        self.assertEqual(caught.exception.code, 143)
        self.assertIsNone(camera._lease)
        self.pipelines[0].stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
