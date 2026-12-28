import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from chatbot_service import (
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_GEMINI_MODEL,
    DOTENV_PATH,
    GEMINI_GENERATE_CONTENT_URL,
    ChatbotAPIError,
    chat_with_gemini,
    get_chatbot_api_key,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.payload


class ChatbotServiceTests(unittest.TestCase):
    @patch("chatbot_service.urllib.request.urlopen")
    def test_sends_gemini_request_with_context_and_bounded_history(self, urlopen):
        urlopen.return_value = FakeResponse({
            "candidates": [{
                "content": {"parts": [{"text": "Risk is model-estimated."}]},
            }],
        })
        history = [
            {"role": "user", "content": f"old question {index}"}
            for index in range(20)
        ]
        history.extend([
            {"role": "user", "content": "Explain my current result"},
            {"role": "assistant", "content": "A prior response"},
        ])

        answer = chat_with_gemini(
            "test-secret",
            history,
            {"selected_location": {"name": "Example Ward"}},
            model=DEFAULT_GEMINI_MODEL,
        )

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(
            request.full_url,
            f"{GEMINI_GENERATE_CONTENT_URL}/{DEFAULT_GEMINI_MODEL}:generateContent",
        )
        self.assertEqual(request.get_header("X-goog-api-key"), "test-secret")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(answer, "Risk is model-estimated.")
        self.assertIn("Example Ward", payload["systemInstruction"]["parts"][0]["text"])
        self.assertNotIn("test-secret", request.data.decode("utf-8"))
        self.assertEqual(len(payload["contents"]), 12)
        self.assertEqual(payload["contents"][-1]["role"], "model")

    @patch("chatbot_service.load_dotenv")
    def test_api_key_is_reloaded_from_project_env_when_resolved(self, load_dotenv):
        def load_test_key(*args, **kwargs):
            os.environ["GEMINI_API_KEY"] = "test-key"

        load_dotenv.side_effect = load_test_key
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_chatbot_api_key(), "test-key")
        load_dotenv.assert_called_once_with(DOTENV_PATH, override=False)

    @patch("chatbot_service.urllib.request.urlopen")
    def test_missing_api_key_fails_before_network_request(self, urlopen):
        with self.assertRaisesRegex(ChatbotAPIError, "GEMINI_API_KEY"):
            chat_with_gemini("", [], {})
        urlopen.assert_not_called()

    @patch("chatbot_service.urllib.request.urlopen")
    def test_rate_limit_has_actionable_safe_error(self, urlopen):
        urlopen.side_effect = urllib.error.HTTPError(
            GEMINI_GENERATE_CONTENT_URL, 429, "rate limited", {}, None
        )
        with self.assertRaisesRegex(ChatbotAPIError, "rate-limiting"):
            chat_with_gemini("test-secret", [], {})

    @patch("chatbot_service.urllib.request.urlopen")
    def test_invalid_api_credential_does_not_expose_secret(self, urlopen):
        urlopen.side_effect = urllib.error.HTTPError(
            GEMINI_GENERATE_CONTENT_URL, 403, "unauthorized", {}, None
        )
        with self.assertRaises(ChatbotAPIError) as caught:
            chat_with_gemini("test-secret", [], {})
        self.assertNotIn("test-secret", str(caught.exception))

    @patch("chatbot_service.urllib.request.urlopen")
    def test_timeout_has_safe_retry_message(self, urlopen):
        urlopen.side_effect = TimeoutError()
        with self.assertRaisesRegex(ChatbotAPIError, "could not be reached in time"):
            chat_with_gemini("test-secret", [], {})

    @patch("chatbot_service.urllib.request.urlopen")
    def test_empty_or_malformed_responses_are_reported(self, urlopen):
        urlopen.return_value = FakeResponse({
            "candidates": [{"content": {"parts": [{"text": ""}]}}],
        })
        with self.assertRaisesRegex(ChatbotAPIError, "empty response"):
            chat_with_gemini("test-secret", [], {})

        urlopen.return_value = FakeResponse({"unexpected": "shape"})
        with self.assertRaisesRegex(ChatbotAPIError, "unexpected response"):
            chat_with_gemini("test-secret", [], {})


if __name__ == "__main__":
    unittest.main()
