import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from object_locator.openrouter_vlm import OpenRouterError, OpenRouterVLMClient  # noqa: E402


class OpenRouterVLMTests(unittest.TestCase):
    def test_rejects_placeholder_key(self):
        with self.assertRaisesRegex(OpenRouterError, "placeholder"):
            OpenRouterVLMClient(
                api_key="<your-openrouter-api-key>",
                model="google/gemini-2.5-flash-lite",
            )

    def test_rejects_non_openrouter_key_shape(self):
        with self.assertRaisesRegex(OpenRouterError, "sk-or-"):
            OpenRouterVLMClient(
                api_key="not-an-openrouter-key",
                model="google/gemini-2.5-flash-lite",
            )

    def test_retries_without_json_schema_when_primary_json_is_incomplete(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        incomplete = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": '{\n  "found":'},
                }
            ]
        }
        complete = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            '{"found": true, "label": "cube", "confidence": 0.8, '
                            '"box_2d": {"y1": 100, "x1": 200, "y2": 600, "x2": 800}, '
                            '"notes": "single visible cube"}'
                        )
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", side_effect=[incomplete, complete]) as post:
            detection = client.detect_object(
                np.zeros((32, 32, 3), dtype=np.uint8),
                "cube",
                retry_without_json_schema=True,
                max_tokens=4096,
                reasoning_effort="low",
            )

        self.assertEqual(post.call_count, 2)
        self.assertTrue(detection.found)
        self.assertEqual(detection.label, "cube")
        first, second = [call.args[0] for call in post.call_args_list]
        self.assertEqual(first['max_tokens'], 4096)
        self.assertEqual(second['max_tokens'], 8192)
        self.assertEqual(second['response_format'], first['response_format'])
        self.assertEqual(second['messages'], first['messages'])
        self.assertEqual(second['reasoning'], {'effort': 'low'})

    def test_repeated_truncation_stops_without_unstructured_fallback(self):
        client = OpenRouterVLMClient(api_key='sk-or-test-key', model='test')
        response = {'choices': [{'finish_reason': 'length', 'message': {'content': '{"found":false}'}}]}
        with patch.object(client, '_post_payload', return_value=response) as post:
            with self.assertRaisesRegex(OpenRouterError, 'finish_reason=length'):
                client.detect_object(np.zeros((32,32,3), dtype=np.uint8), 'cap', max_tokens=4096)
        self.assertEqual(post.call_count, 2)
        self.assertTrue(all('response_format' in c.args[0] for c in post.call_args_list))

    def test_non_truncated_parse_failure_still_has_schema_fallback(self):
        client = OpenRouterVLMClient(api_key='sk-or-test-key', model='test')
        response = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'invalid JSON'}}]}
        with patch.object(client, '_post_payload', return_value=response) as post:
            with self.assertRaises(OpenRouterError):
                client.detect_object(np.zeros((32,32,3), dtype=np.uint8), 'cap')
        self.assertEqual(post.call_count, 2)
        self.assertNotIn('response_format', post.call_args_list[1].args[0])

    def test_accepts_list_bbox_and_missing_found_fields(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"box_2d": [250, 125, 750, 875], "label": "red cube"}'
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", return_value=response):
            detection = client.detect_object(
                np.zeros((32, 32, 3), dtype=np.uint8),
                "red cube",
                retry_without_json_schema=False,
            )

        self.assertTrue(detection.found)
        self.assertEqual(detection.confidence, 0.75)
        self.assertEqual(detection.bbox.x_min, 4)
        self.assertEqual(detection.bbox.y_max, 24)

    def test_accepts_nested_list_bbox(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": '{"box_2d": [[250, 125, 750, 875]], "label": "red cube"}'
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", return_value=response):
            detection = client.detect_object(
                np.zeros((32, 32, 3), dtype=np.uint8),
                "red cube",
                retry_without_json_schema=False,
            )

        self.assertTrue(detection.found)
        self.assertEqual(detection.bbox.x_max, 28)

    def test_accepts_legacy_pixel_bbox_dict(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            '{"box_2d": {"x_min": 2, "y_min": 3, "x_max": 12, "y_max": 18}, '
                            '"label": "red cube"}'
                        )
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", return_value=response):
            detection = client.detect_object(
                np.zeros((32, 32, 3), dtype=np.uint8),
                "red cube",
                retry_without_json_schema=False,
            )

        self.assertTrue(detection.found)
        self.assertEqual(detection.bbox.x_min, 2)
        self.assertEqual(detection.bbox.y_max, 18)

    def test_yxyx_bbox_falls_back_to_pixels_when_keypoints_fit(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            '{"found": true, "label": "upright test tube", '
                            '"confidence": 0.95, '
                            '"box_2d": {"y1": 333, "x1": 279, "y2": 424, "x2": 318}, '
                            '"orientation": {"head_px": {"x": 293, "y": 352}, '
                            '"tail_px": {"x": 305, "y": 421}}, '
                            '"notes": "upright tube"}'
                        )
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", return_value=response):
            detection = client.detect_object(
                np.zeros((480, 640, 3), dtype=np.uint8),
                "upright test tube",
                retry_without_json_schema=False,
            )

        self.assertTrue(detection.found)
        self.assertEqual(detection.bbox.x_min, 279)
        self.assertEqual(detection.bbox.y_min, 333)
        self.assertEqual(detection.bbox.x_max, 318)
        self.assertEqual(detection.bbox.y_max, 424)

    def test_parses_orientation_keypoints(self):
        client = OpenRouterVLMClient(
            api_key="sk-or-test-key",
            model="google/gemini-2.5-flash-lite",
        )
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": (
                            '{"found": true, "label": "leftmost sample bottle", '
                            '"confidence": 0.9, '
                            '"box_2d": {"y1": 100, "x1": 200, "y2": 600, "x2": 800}, '
                            '"orientation": {"head_px": {"x": 70, "y": 20}, '
                            '"tail_px": {"x": 25, "y": 55}}, '
                            '"notes": "leftmost visible bottle"}'
                        )
                    },
                }
            ]
        }

        with patch.object(client, "_post_payload", return_value=response):
            detection = client.detect_object(
                np.zeros((100, 100, 3), dtype=np.uint8),
                "leftmost sample bottle",
                retry_without_json_schema=False,
            )

        self.assertTrue(detection.found)
        self.assertIsNotNone(detection.head_px)
        self.assertIsNotNone(detection.tail_px)
        self.assertEqual(detection.head_px.x, 70)
        self.assertEqual(detection.tail_px.y, 55)


if __name__ == "__main__":
    unittest.main()
