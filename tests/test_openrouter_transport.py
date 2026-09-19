import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from object_locator.openrouter_vlm import OpenRouterError, OpenRouterVLMClient


class OpenRouterTransportTests(unittest.TestCase):
    def client(self):
        return OpenRouterVLMClient(api_key="sk-or-test-key", model="test-model")

    def response(self, status=200):
        return Mock(status_code=status, text="test response", json=Mock(return_value={"choices": []}))

    def test_tls_eof_retries_same_payload_without_disabling_verification(self):
        payload = {"model": "test-model", "messages": [{"content": "same image"}]}
        eof = requests.exceptions.SSLError("[SSL: UNEXPECTED_EOF_WHILE_READING]")
        with patch("object_locator.openrouter_vlm.requests.post", side_effect=[eof, self.response()]) as post, \
                patch("object_locator.openrouter_vlm.time.sleep") as sleep:
            self.assertEqual(self.client()._post_payload(payload), {"choices": []})
            self.assertEqual(post.call_count, 2)
            for call in post.call_args_list:
                self.assertIs(call.kwargs["json"], payload)
                self.assertNotEqual(call.kwargs.get("verify"), False)
            sleep.assert_called_once_with(1.0)

    def test_connection_failure_has_a_three_attempt_limit(self):
        with patch("object_locator.openrouter_vlm.requests.post", side_effect=requests.ConnectionError("connection reset")) as post, \
                patch("object_locator.openrouter_vlm.time.sleep") as sleep:
            with self.assertRaisesRegex(OpenRouterError, "after 3 attempt"):
                self.client()._post_payload({})
            self.assertEqual(post.call_count, 3)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 2.0])

    def test_certificate_failures_are_not_retried(self):
        with patch("object_locator.openrouter_vlm.requests.post", side_effect=requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED")) as post, \
                patch("object_locator.openrouter_vlm.time.sleep") as sleep:
            with self.assertRaises(OpenRouterError):
                self.client()._post_payload({})
            self.assertEqual(post.call_count, 1)
            sleep.assert_not_called()

    def test_http_errors_are_not_transport_retries(self):
        for status in (400, 401, 402, 422):
            with self.subTest(status=status), patch("object_locator.openrouter_vlm.requests.post", return_value=self.response(status)) as post, \
                    patch("object_locator.openrouter_vlm.time.sleep") as sleep:
                with self.assertRaises(OpenRouterError) as error:
                    self.client()._post_payload({})
                self.assertEqual(error.exception.status_code, status)
                self.assertEqual(post.call_count, 1)
                sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
