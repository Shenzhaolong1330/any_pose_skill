#!/usr/bin/env python3
"""Read-only USB diagnostics by default; optional local RGB-D captures, never reset/VLM/RPC."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


def usb_inventory():
    devices = []
    root = Path('/sys/bus/usb/devices')
    def read(path):
        try:
            return path.read_text().strip()
        except OSError:
            return None
    for device in sorted(root.glob('*')):
        product = read(device / 'product')
        if not product or 'realsense' not in product.lower():
            continue
        path = device.name
        hubs = []
        while '.' in path:
            path = path.rsplit('.', 1)[0]
            hubs.append({'path': path, 'product': read(root / path / 'product'),
                         'power_control': read(root / path / 'power/control')})
        devices.append({'usb_path': device.name, 'product': product,
                        'usb_descriptor_serial': read(device / 'serial'),
                        'speed_mbps': read(device / 'speed'), 'bus': read(device / 'busnum'),
                        'device': read(device / 'devnum'), 'power_control': read(device / 'power/control'),
                        'runtime_status': read(device / 'power/runtime_status'), 'upstream_hubs': hubs})
    return devices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Open only the serial in --config; save RGB locally. No reset.')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--cycles', type=int, default=3)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if args.capture and (args.config is None or args.cycles < 1 or args.cycles > 10):
        parser.error('--capture requires --config and --cycles in [1,10]')
    report = {'mode': 'capture' if args.capture else 'read_only', 'usb_devices': usb_inventory(),
              'serial_note': 'USB descriptor serial and RealSense SDK serial can differ; capture uses config SDK serial.'}
    try:
        logs = subprocess.run(['journalctl', '-k', '-n', '180', '--no-pager', '-o', 'short-iso'],
                              capture_output=True, text=True, timeout=5)
        report['recent_usb_errors'] = [line for line in logs.stdout.splitlines()
            if any(word in line.lower() for word in ('usb', 'uvc', 'hub'))
            and any(word in line.lower() for word in ('error', 'failed', 'cannot', 'disconnect', 'reset'))][-40:]
        if logs.returncode:
            report['kernel_log_error'] = logs.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        report['kernel_log_error'] = str(exc)
    directory = Path(f'/tmp/agentic_skills_realsense_{os.getuid()}')
    report['camera_session_records'] = []
    for path in directory.glob('*.lock'):
        try:
            report['camera_session_records'].append(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass
    if not args.capture:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    output = args.output_dir or Path('/tmp/agentic_skills_runs') / f'realsense_check_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if output.exists() and any(output.iterdir()):
        parser.error('--output-dir must be empty')
    output.mkdir(parents=True, exist_ok=True)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
        import cv2
        import numpy as np
        from object_locator.config import load_config
        from object_locator.realsense_camera import RealSenseCamera
        config = load_config(args.config).realsense
        if not config.serial_number:
            raise ValueError('Diagnostic capture requires an explicit SDK serial in config')
        report['sdk_serial'] = config.serial_number
        report['captures'] = []
        for index in range(1, args.cycles + 1):
            with RealSenseCamera(serial_number=config.serial_number, width=config.width, height=config.height,
                                 fps=config.fps, visual_preset=config.visual_preset, reset_on_start=False) as camera:
                frame = camera.capture(warmup_frames=config.warmup_frames, timeout_ms=5000, retries=1)
                valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
                if not valid.any():
                    raise RuntimeError('No valid depth pixels')
                if not cv2.imwrite(str(output / f'rgb_{index}.jpg'), frame.color_bgr):
                    raise RuntimeError('Failed to save local RGB image')
                entry = {'cycle': index, 'timestamp_ms': frame.timestamp_ms,
                         'shape': list(frame.color_bgr.shape), 'valid_depth_pixels': int(valid.sum())}
                report['captures'].append(entry)
                print(json.dumps(entry), flush=True)
        report['ok'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report.update(ok=False, error=str(exc) or 'interrupted')
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'ok': report['ok'], 'artifacts': str(output), 'error': report.get('error')}, ensure_ascii=False))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
