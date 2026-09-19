from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .models import CameraIntrinsics
from .realsense_session import CameraLease, CameraInUseError, CameraResetCooldownError


@dataclass(frozen=True)
class FrameBundle:
    color_bgr: np.ndarray
    depth_m: np.ndarray
    intrinsics: CameraIntrinsics
    timestamp_ms: float


@dataclass(frozen=True)
class RealSenseDeviceInfo:
    name: str
    serial_number: str
    firmware_version: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "name": self.name,
            "serial_number": self.serial_number,
            "firmware_version": self.firmware_version,
        }


def list_realsense_devices() -> list[RealSenseDeviceInfo]:
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "pyrealsense2 is not installed. Install dependencies with `pip install -e .`."
        ) from exc

    devices = []
    context = rs.context()
    for device in context.query_devices():
        name = _device_info(device, rs.camera_info.name) or "Unknown RealSense"
        serial = _device_info(device, rs.camera_info.serial_number) or ""
        firmware = _device_info(device, rs.camera_info.firmware_version)
        devices.append(
            RealSenseDeviceInfo(
                name=name,
                serial_number=serial,
                firmware_version=firmware,
            )
        )
    return devices


def _device_info(device, key) -> str | None:
    try:
        if device.supports(key):
            return str(device.get_info(key))
    except RuntimeError:
        return None
    return None


class RealSenseCamera:
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial_number: str | None = None,
        visual_preset: int | None = None,
        reset_on_start: bool = False,
        reset_wait_s: float = 5.0,
    ) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                "pyrealsense2 is not installed. Install dependencies with `pip install -e .`."
            ) from exc

        self.rs = rs
        self.width = width
        self.height = height
        self.fps = fps
        self.serial_number = str(serial_number) if serial_number else None
        self.visual_preset = visual_preset
        self.reset_on_start = reset_on_start
        self.reset_wait_s = reset_wait_s
        self._make_pipeline_objects()
        self.profile = None
        self.depth_scale = None
        self.started = False
        self._lease = None

    def _make_pipeline_objects(self) -> None:
        rs = self.rs
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = rs.align(rs.stream.color)

    def __enter__(self) -> "RealSenseCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if self.started:
            return
        if not self.serial_number:
            devices = list_realsense_devices()
            if len(devices) != 1 or not devices[0].serial_number:
                raise RuntimeError("Specify RealSense serial_number when zero or multiple cameras are connected")
            self.serial_number = devices[0].serial_number
        self._lease = CameraLease(self.serial_number)
        self._lease.acquire()  # Busy is not a USB failure and must never reset the owner.
        try:
            if self.pipeline is None:
                self._make_pipeline_objects()
            if self.reset_on_start:
                self._hardware_reset()
                self._make_pipeline_objects()
            self._start_stream()
        except BaseException:
            self.pipeline = self.config = self.align = None
            self._lease.release()
            self._lease = None
            raise

    def _start_stream(self) -> None:
        rs = self.rs
        if self.serial_number:
            self.config.enable_device(self.serial_number)
        self.config.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )
        self.config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )
        try:
            # Configure the selected device before streaming. Updating the D435i
            # preset after pipeline.start issued get_xu while frames were active
            # and produced EBUSY on repeated capture sessions.
            if self.visual_preset is not None:
                resolved = self.config.resolve(rs.pipeline_wrapper(self.pipeline))
                self._apply_depth_options(resolved.get_device().first_depth_sensor())
            self.profile = self.pipeline.start(self.config)
            self.started = True
            depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = float(depth_sensor.get_depth_scale())
        except BaseException:
            # __exit__ is not called when __enter__/start fails. Also attempt
            # cleanup if pipeline.start itself partially opened the device.
            try:
                self.pipeline.stop()
            except RuntimeError as cleanup_error:
                if self.started:
                    self.started = False
                    self.profile = None
                    self.depth_scale = None
                    raise RuntimeError(
                        "Failed to release RealSense pipeline after initialization error; "
                        "automatic reopen cancelled"
                    ) from cleanup_error
            self.started = False
            self.profile = None
            self.depth_scale = None
            raise

    def stop(self) -> None:
        try:
            if self.started:
                self.pipeline.stop()
        except RuntimeError as exc:
            raise RuntimeError(f"Failed to release RealSense pipeline; automatic reopen cancelled: {exc}") from exc
        finally:
            self.started = False
            self.profile = self.depth_scale = None
            self.pipeline = self.config = self.align = None
            if self._lease is not None:
                self._lease.release()
                self._lease = None

    def warmup(self, frames: int = 30, *, timeout_ms: int = 15000, retries: int = 3) -> None:
        for _ in range(max(0, frames)):
            self._wait_for_frames(timeout_ms=timeout_ms, retries=retries)

    def capture(
        self,
        *,
        warmup_frames: int = 0,
        timeout_ms: int = 15000,
        retries: int = 3,
    ) -> FrameBundle:
        if not self.started:
            self.start()
        if warmup_frames:
            self.warmup(warmup_frames, timeout_ms=timeout_ms, retries=retries)

        frames = self._wait_for_frames(timeout_ms=timeout_ms, retries=retries)
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("failed to capture synchronized color/depth frames")

        depth_raw = np.asanyarray(depth_frame.get_data())
        color_bgr = np.asanyarray(color_frame.get_data()).copy()
        depth_m = depth_raw.astype(np.float32) * float(self.depth_scale)
        intrinsics = CameraIntrinsics.from_realsense(
            color_frame.profile.as_video_stream_profile().intrinsics
        )

        return FrameBundle(
            color_bgr=color_bgr,
            depth_m=depth_m,
            intrinsics=intrinsics,
            timestamp_ms=float(color_frame.get_timestamp()),
        )

    def _wait_for_frames(self, *, timeout_ms: int, retries: int):
        timeout_ms = max(1000, int(timeout_ms))
        retries = max(1, int(retries))
        last_error = None
        for attempt in range(1, retries + 1):
            try:
                return self.pipeline.wait_for_frames(timeout_ms)
            except RuntimeError as exc:
                last_error = exc
                message = str(exc).lower()
                if not ("frame" in message and ("arriv" in message or "timeout" in message)):
                    raise  # UVC/device/configuration faults are not dropped frames.
                if attempt < retries:
                    time.sleep(0.25)
        raise RuntimeError(
            f"RealSense frame did not arrive within {timeout_ms} ms "
            f"after {retries} attempt(s): {last_error}"
        ) from last_error

    def _apply_depth_options(self, depth_sensor) -> None:
        if self.visual_preset is None:
            return
        option = self.rs.option.visual_preset
        if not depth_sensor.supports(option):
            raise RuntimeError("RealSense depth sensor does not support visual_preset")
        desired = float(self.visual_preset)
        # Avoid a redundant UVC SET_CUR on every short-lived capture process.
        if float(depth_sensor.get_option(option)) != desired:
            depth_sensor.set_option(option, desired)

    def _hardware_reset(self) -> None:
        if self._lease is None:
            raise RuntimeError("RealSense reset requires exclusive camera ownership")
        device = self._find_reset_device()
        serial = _device_info(device, self.rs.camera_info.serial_number)
        self._lease.before_reset()
        try:
            device.hardware_reset()
        except RuntimeError as exc:
            target = f" serial_number={serial}" if serial else ""
            raise RuntimeError(f"failed to hardware-reset RealSense{target}: {exc}") from exc

        wait_s = max(0.0, float(self.reset_wait_s))
        if wait_s <= 0:
            return

        # Enumeration can return before UVC controls are ready. Honour the full
        # configured settling interval, even if the serial reappears immediately.
        time.sleep(wait_s)
        if serial and not self._serial_is_present(serial):
            raise RuntimeError(
                f"RealSense serial_number={serial} did not reappear after "
                f"hardware reset and {wait_s}s wait"
            )

    def _find_reset_device(self):
        devices = list(self.rs.context().query_devices())
        if not devices:
            raise RuntimeError("no RealSense device found to hardware-reset")
        if not self.serial_number:
            return devices[0]

        for device in devices:
            serial = _device_info(device, self.rs.camera_info.serial_number)
            if serial == self.serial_number:
                return device
        raise RuntimeError(
            f"RealSense serial_number={self.serial_number} was not found for hardware reset"
        )

    def _serial_is_present(self, serial_number: str) -> bool:
        try:
            devices = self.rs.context().query_devices()
        except RuntimeError:
            return False
        for device in devices:
            if _device_info(device, self.rs.camera_info.serial_number) == serial_number:
                return True
        return False
