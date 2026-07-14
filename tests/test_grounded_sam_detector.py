import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_locator.grounded_sam_detector import (  # noqa: E402
    GroundedSamConfig,
    GroundedSamDetector,
    bbox_from_mask,
    build_grounding_dino_inputs,
    choose_sam_mask,
    estimate_sample_bottle_keypoints,
    select_candidate,
)
from object_locator.models import BoundingBox, DetectionResult, PixelPoint  # noqa: E402


class GroundedSamDetectorTests(unittest.TestCase):
    def test_build_grounding_dino_inputs_uses_plain_text_prompt(self):
        calls = {}

        class FakeProcessor:
            def __call__(self, **kwargs):
                calls.update(kwargs)
                return {"ok": True}

        result = build_grounding_dino_inputs(FakeProcessor(), object(), "sample bottle.")

        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls["text"], "sample bottle.")
        self.assertEqual(calls["return_tensors"], "pt")

    def test_selects_leftmost_candidate(self):
        result = {
            "boxes": np.array([[50, 10, 90, 40], [10, 20, 30, 50]], dtype=np.float32),
            "scores": np.array([0.9, 0.7], dtype=np.float32),
            "labels": ["sample bottle", "sample bottle"],
        }

        candidate = select_candidate(
            result,
            image_shape_hw=(100, 100),
            selection="leftmost",
            min_box_area_px=10,
            max_box_area_ratio=0.8,
        )

        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.bbox.x_min, 10)

    def test_choose_sam_mask_uses_highest_score(self):
        masks = np.zeros((1, 3, 12, 12), dtype=bool)
        masks[0, 0, 1:3, 1:3] = True
        masks[0, 1, 2:8, 2:8] = True
        masks[0, 2, 4:6, 4:6] = True
        scores = np.array([[[0.2, 0.9, 0.4]]], dtype=np.float32)

        mask, score = choose_sam_mask(masks, scores)

        self.assertEqual(score, np.float32(0.9))
        self.assertEqual(int(mask.sum()), 36)

    def test_bbox_from_mask(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[5:10, 7:15] = True

        bbox = bbox_from_mask(mask)

        self.assertEqual(bbox, BoundingBox(7.0, 5.0, 15.0, 10.0))

    def test_estimates_sample_bottle_keypoints_from_mask_and_black_cap(self):
        image = np.full((80, 160, 3), 220, dtype=np.uint8)
        mask = np.zeros((80, 160), dtype=bool)
        mask[35:45, 40:120] = True
        image[35:45, 105:120] = 10

        head, tail = estimate_sample_bottle_keypoints(
            image,
            mask,
            BoundingBox(40, 35, 120, 45),
            cap_dark_threshold=50,
            cap_min_area_px=10,
        )

        self.assertIsNotNone(head)
        self.assertIsNotNone(tail)
        self.assertGreater(head.x, tail.x)
        self.assertGreater(head.x, 105)
        self.assertLess(tail.x, 55)

    def test_estimates_topmost_keypoint_from_vertical_mask(self):
        image = np.full((120, 100, 3), 220, dtype=np.uint8)
        mask = np.zeros((120, 100), dtype=bool)
        mask[15:95, 45:55] = True

        head, tail = estimate_sample_bottle_keypoints(
            image,
            mask,
            BoundingBox(45, 15, 55, 95),
            cap_endpoint_rule="topmost",
            cap_dark_threshold=50,
            cap_min_area_px=10,
        )

        self.assertIsNotNone(head)
        self.assertIsNotNone(tail)
        self.assertLess(head.y, tail.y)
        self.assertAlmostEqual(head.x, tail.x, delta=1.0)

    def test_estimates_topmost_keypoint_from_tilted_mask(self):
        image = np.full((120, 120, 3), 220, dtype=np.uint8)
        mask = np.zeros((120, 120), dtype=bool)
        for offset in range(70):
            y = 20 + offset
            x = 35 + offset // 2
            mask[y - 2 : y + 3, x - 3 : x + 4] = True

        head, tail = estimate_sample_bottle_keypoints(
            image,
            mask,
            BoundingBox(30, 15, 75, 95),
            cap_endpoint_rule="topmost",
            cap_dark_threshold=50,
            cap_min_area_px=10,
        )

        self.assertIsNotNone(head)
        self.assertIsNotNone(tail)
        self.assertLess(head.y, tail.y)
        self.assertLess(head.x, tail.x)

    def test_refines_vlm_bbox_with_sam_mask_and_replaces_vlm_tail(self):
        image = np.full((80, 160, 3), 220, dtype=np.uint8)
        mask = np.zeros((80, 160), dtype=bool)
        mask[35:45, 40:120] = True
        image[35:45, 105:120] = 10
        detector = GroundedSamDetector(
            GroundedSamConfig(
                min_mask_area_px=10,
                cap_dark_threshold=50,
                cap_min_area_px=10,
            )
        )
        detector._bgr_to_pil = lambda _image: object()
        detector._segment_with_sam = lambda _pil, _bbox: (mask, 0.9)
        vlm_detection = DetectionResult(
            found=True,
            label="test tube",
            confidence=0.8,
            bbox=BoundingBox(35, 30, 125, 50),
            source="vlm",
            head_px=PixelPoint(1, 1),
            tail_px=PixelPoint(2, 2),
        )

        refined = detector.refine_detection_with_sam(image, vlm_detection)

        self.assertEqual(refined.source, "vlm+sam")
        self.assertGreater(refined.head_px.x, 105)
        self.assertLess(refined.tail_px.x, 55)
        self.assertNotEqual(refined.tail_px, vlm_detection.tail_px)
        self.assertEqual(refined.bbox, BoundingBox(40.0, 35.0, 120.0, 45.0))


if __name__ == "__main__":
    unittest.main()
