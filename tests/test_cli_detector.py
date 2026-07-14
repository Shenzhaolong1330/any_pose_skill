import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_locator.cli import (  # noqa: E402
    _bbox_corner_points,
    _estimate_position_for_anchor,
    _maybe_archive_vlm_response,
    _maybe_save_result_json,
    _position_box_for_detection,
    _tail_to_head_points,
    _validate_or_replace_vlm_detection,
    _write_capture_ready_file,
)
from object_locator.geometry import DepthEstimatorConfig  # noqa: E402
from object_locator.models import BoundingBox, CameraIntrinsics, DetectionResult, PixelPoint  # noqa: E402


class CliDetectorTests(unittest.TestCase):
    def test_capture_ready_file_is_written_atomically_with_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "capture-ready.json"

            _write_capture_ready_file(str(path), 1234.5)

            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(payload["capture_ready"])
            self.assertEqual(payload["camera_timestamp_ms"], 1234.5)
            self.assertIsInstance(payload["pid"], int)
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_vlm_color_guard_replaces_bbox_without_target_color(self):
        image = np.full((120, 160, 3), 255, dtype=np.uint8)
        image[45:75, 70:105] = (0, 0, 220)
        vlm_detection = DetectionResult(
            found=True,
            label="red cube",
            confidence=0.95,
            bbox=BoundingBox(10, 10, 40, 40),
            source="vlm",
        )
        runtime = {
            "target": "red cube",
            "detector_color": "auto",
            "validate_vlm_color": True,
            "min_vlm_color_ratio": 0.02,
            "fallback_to_color_on_vlm_mismatch": True,
            "color_min_area_px": 100,
            "color_max_area_ratio": 0.2,
            "color_min_saturation": 60,
            "color_min_value": 40,
            "color_morph_kernel": 5,
            "vlm_response": None,
        }

        detection = _validate_or_replace_vlm_detection(image, runtime, vlm_detection)

        self.assertEqual(detection.source, "color:red")
        self.assertLessEqual(detection.bbox.x_min, 70)
        self.assertGreaterEqual(detection.bbox.x_max, 105)

    def test_position_box_uses_head_anchor_when_available(self):
        detection = DetectionResult(
            found=True,
            label="sample bottle",
            confidence=0.8,
            bbox=BoundingBox(10, 20, 80, 90),
            head_px=PixelPoint(70, 30),
            tail_px=PixelPoint(20, 80),
        )

        box, anchor = _position_box_for_detection(
            detection,
            {"position_anchor": "auto", "anchor_radius_px": 5},
        )

        self.assertEqual(anchor, "head")
        self.assertEqual(box, BoundingBox(65, 25, 75, 35))

    def test_position_box_uses_tail_anchor_when_requested(self):
        detection = DetectionResult(
            found=True,
            label="sample bottle",
            confidence=0.8,
            bbox=BoundingBox(10, 20, 80, 90),
            head_px=PixelPoint(70, 30),
            tail_px=PixelPoint(20, 80),
        )

        box, anchor = _position_box_for_detection(
            detection,
            {"position_anchor": "tail", "anchor_radius_px": 6},
        )

        self.assertEqual(anchor, "tail")
        self.assertEqual(box, BoundingBox(14, 74, 26, 86))

    def test_position_box_falls_back_to_bbox_when_tail_unavailable(self):
        detection = DetectionResult(
            found=True,
            label="sample bottle",
            confidence=0.8,
            bbox=BoundingBox(10, 20, 80, 90),
            head_px=PixelPoint(70, 30),
        )

        box, anchor = _position_box_for_detection(
            detection,
            {"position_anchor": "tail", "anchor_radius_px": 6},
        )

        self.assertEqual(anchor, "bbox")
        self.assertEqual(box, detection.bbox)

    def test_position_box_accepts_bbox_corners_anchor(self):
        detection = DetectionResult(
            found=True,
            label="rack hole",
            confidence=0.8,
            bbox=BoundingBox(10, 20, 80, 90),
        )

        box, anchor = _position_box_for_detection(
            detection,
            {"position_anchor": "bbox_corners", "anchor_radius_px": 3},
        )

        self.assertEqual(anchor, "bbox_corners")
        self.assertEqual(box, detection.bbox)

    def test_bbox_corners_anchor_falls_back_to_bbox_depth_when_corners_are_missing(self):
        depth = np.zeros((120, 160), dtype=np.float32)
        depth[48:54, 68:74] = 1.2
        intrinsics = CameraIntrinsics(width=160, height=120, fx=100.0, fy=100.0, ppx=80.0, ppy=60.0)
        box = BoundingBox(60, 40, 80, 60)

        position, anchor = _estimate_position_for_anchor(
            depth,
            intrinsics,
            box,
            DepthEstimatorConfig(
                min_samples=5,
                fallback_min_samples=1,
                inner_ratio=1.0,
                max_expand_ratio=1.0,
                expand_steps=0,
                strategy="median",
            ),
            "bbox_corners",
            0,
        )

        self.assertEqual(anchor, "bbox_corners_fallback_bbox")
        self.assertEqual(position.strategy, "median")
        self.assertGreater(position.sample_count, 0)

    def test_tail_to_head_points_preserve_expected_keys_when_missing(self):
        points = _tail_to_head_points(None)

        self.assertEqual(
            points,
            {
                "tail_to_head_1_4": None,
                "tail_to_head_1_5": None,
                "tail_to_head_1_3": None,
            },
        )

    def test_tail_to_head_points_returns_orientation_points(self):
        orientation = SimpleNamespace(
            tail_to_head_points_m={
                "tail_to_head_1_4": (1.0, 2.0, 3.0),
                "tail_to_head_1_5": (4.0, 5.0, 6.0),
                "tail_to_head_1_3": (7.0, 8.0, 9.0),
            }
        )

        points = _tail_to_head_points(orientation)

        self.assertEqual(points["tail_to_head_1_4"], (1.0, 2.0, 3.0))
        self.assertEqual(points["tail_to_head_1_5"], (4.0, 5.0, 6.0))
        self.assertEqual(points["tail_to_head_1_3"], (7.0, 8.0, 9.0))

    def test_bbox_corner_points_returns_nulls_for_invalid_depth(self):
        depth = np.zeros((120, 160), dtype=np.float32)
        intrinsics = CameraIntrinsics(width=160, height=120, fx=100.0, fy=100.0, ppx=80.0, ppy=60.0)

        points = _bbox_corner_points(
            depth,
            intrinsics,
            BoundingBox(60, 40, 80, 60),
            DepthEstimatorConfig(fallback_min_samples=1),
            0,
        )

        self.assertEqual(
            points,
            {
                "bbox_x1_y1": None,
                "bbox_x2_y1": None,
                "bbox_x1_y2": None,
                "bbox_x2_y2": None,
            },
        )

    def test_result_json_history_uses_run_id_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = {"history_dir": directory, "result_json": None, "run_id": "run-001"}
            result = {"found": True, "debug_outputs": {}}

            _maybe_save_result_json(runtime, result)

            result_path = Path(directory) / "run-001" / "result.json"
            self.assertTrue(result_path.exists())
            self.assertEqual(result["debug_outputs"]["result_json_history"], str(result_path))

    def test_result_json_template_uses_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = {
                "history_dir": None,
                "result_json": str(Path(directory) / "{run_id}.json"),
                "run_id": "run-003",
            }
            result = {"found": True, "debug_outputs": {}}

            _maybe_save_result_json(runtime, result)

            result_path = Path(directory) / "run-003.json"
            self.assertTrue(result_path.exists())
            self.assertEqual(result["debug_outputs"]["result_json"], str(result_path))

    def test_archives_detector_trace_when_present(self):
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "latest_vlm_response.json"
            trace_path.write_text('{"vlm_called": false}', encoding="utf-8")
            runtime = {
                "history_dir": str(Path(directory) / "history"),
                "run_id": "run-002",
                "vlm_response": str(trace_path),
            }
            result = {"found": True, "debug_outputs": {}}

            _maybe_archive_vlm_response(runtime, result)

            archive_path = Path(directory) / "history" / "run-002" / "detector_trace.json"
            self.assertTrue(archive_path.exists())
            self.assertEqual(
                result["debug_outputs"]["detector_trace_history"], str(archive_path)
            )


if __name__ == "__main__":
    unittest.main()
