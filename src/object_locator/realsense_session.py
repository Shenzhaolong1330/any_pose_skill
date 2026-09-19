"""Per-device ownership and reset cooldown shared by local RealSense clients."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


class CameraInUseError(RuntimeError):
    pass


class CameraResetCooldownError(RuntimeError):
    pass


class CameraLease:
    def __init__(self, serial: str, *, directory: Path | None = None):
        if not serial:
            raise ValueError("RealSense ownership requires a device serial")
        self.serial = serial
        self.directory = directory or Path(f"/tmp/agentic_skills_realsense_{os.getuid()}")
        self.path = self.directory / (hashlib.sha256(serial.encode()).hexdigest() + ".lock")
        self.file = None
        self.state = {}

    def acquire(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        stream = os.fdopen(fd, "r+", encoding="utf-8")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            raise CameraInUseError(
                f"RealSense camera is already in use (serial={self.serial}); "
                "stop the owning capture/service before opening it; do not reset it"
            ) from None
        self.file = stream
        try:
            try:
                state = json.load(stream)
                self.state = state if isinstance(state, dict) else {}
            except ValueError:
                self.state = {}
            self.state.update(serial=self.serial, owner_pid=os.getpid())
            self._write()
        except BaseException:
            self.release()
            raise

    def _write(self):
        self.file.seek(0)
        self.file.truncate()
        json.dump(self.state, self.file)
        self.file.flush()

    def before_reset(self):
        if self.file is None:
            raise RuntimeError("RealSense reset requires exclusive camera ownership")
        now = time.time()
        previous = self.state.get("reset_at", 0)
        remaining = 60.0 - (now - previous)
        if remaining > 0:
            raise CameraResetCooldownError(
                f"RealSense reset cooldown active (serial={self.serial}, remaining={remaining:.1f}s); "
                "reset attempts are limited to one per 60 seconds; inspect USB connection"
            )
        # Charge the attempt BEFORE SDK I/O: a failed/reset-killed process must
        # not allow another CLI to immediately repeat the same reset.
        self.state["reset_at"] = now
        self._write()
        os.fsync(self.file.fileno())

    def release(self):
        if self.file is not None:
            try:
                self.state["owner_pid"] = None
                self._write()
            finally:
                self.file.close()  # flock is also released on process exit.
                self.file = None
