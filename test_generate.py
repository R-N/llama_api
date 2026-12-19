import asyncio
import hashlib
import hmac
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException, Request

import app


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def n_ctx(self):
        return 220

    def tokenize(self, text, add_bos=True, special=True):
        return list(text)  # One token per byte keeps prompt-budget assertions deterministic.

    def __call__(self, prompt, **kwargs):
        self.calls.append(kwargs)
        text, reason = next(self.responses)
        if kwargs.get("stream"):
            return iter([
                {"choices": [{"text": text, "finish_reason": None}]},
                {"choices": [{"text": "", "finish_reason": reason}]},
            ])
        return {"choices": [{"text": text, "finish_reason": reason}]}


class GenerationTest(unittest.IsolatedAsyncioTestCase):
    async def call(self, fake_model, **payload):
        with patch.object(app, "load_model", new=AsyncMock(return_value=fake_model)):
            response = await app.generate(None, app.PromptRequest(**payload), None)
        return json.loads(response.body)

    async def test_diagnostics_reports_fitted_prompt_and_terminal_finish(self):
        model = FakeModel([("", "stop"), ("answer", "length")])
        with patch.object(app.time, "perf_counter", side_effect=[10, 10.2, 10.3, 10.4, 10.5, 10.6]):
            result = await self.call(
                model, model="test.gguf", role="support", article="evidence " * 100,
                chat_history=[{"senderId": "u", "message": "question"}],
                max_tokens=40, diagnostics=True,
            )
        self.assertEqual(result["response"], "answer")
        self.assertEqual(result["finish_reason"], "length")
        metrics = result["diagnostics"]
        self.assertEqual(metrics["model"], "test.gguf")
        self.assertEqual(metrics["output_tokens"], 6)
        self.assertEqual(metrics["history_rows"], 1)
        self.assertTrue(metrics["article_trimmed"])
        self.assertLessEqual(metrics["prompt_tokens"], 180)
        self.assertEqual(metrics["finish_reason"], "length")
        self.assertAlmostEqual(metrics["queue_ms"], 200)
        self.assertAlmostEqual(metrics["inference_ms"], 400)
        self.assertAlmostEqual(metrics["first_token_ms"], 100)
        self.assertEqual(len(model.calls), 2)
        self.assertTrue(all(call["stream"] for call in model.calls))

    async def test_normal_response_retains_finish_reason_without_streaming(self):
        model = FakeModel([(" ok ", "length")])
        result = await self.call(model, prompt="hello")
        self.assertEqual(result, {"response": "ok", "finish_reason": "length"})
        self.assertNotIn("stream", model.calls[0])

    async def test_cancelled_request_keeps_model_locked_until_worker_finishes(self):
        entered = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()

        class BlockingModel:
            calls = 0

            def __call__(self, prompt, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    if not release.wait(2):
                        raise RuntimeError("first call was not released")
                else:
                    second_entered.set()
                return {"choices": [{"text": "ok", "finish_reason": "stop"}]}

        model = BlockingModel()
        first = asyncio.create_task(app.generate_async(model, "lock-test", "first"))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(app.generate_async(model, "lock-test", "second"))
            self.assertFalse(await asyncio.to_thread(second_entered.wait, 0.05))
        finally:
            release.set()
        self.assertEqual((await asyncio.wait_for(second, 2))[0], "ok")
        self.assertTrue(second_entered.is_set())

    def test_resolves_model_files_in_hub_weights_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "helpdesk-llm-model" / "model.gguf"
            model.parent.mkdir()
            model.touch()
            with patch.object(app, "MODEL_DIR", str(root)):
                self.assertEqual(app.resolve_model_path("model.gguf"), str(model))
                self.assertEqual(app.resolve_model_path("../model.gguf"), str(model))
                self.assertEqual(app.resolve_model_path("missing.gguf"), str(root / "missing.gguf"))
            duplicate = root / "other-model" / "model.gguf"
            duplicate.parent.mkdir()
            duplicate.touch()
            with patch.object(app, "MODEL_DIR", str(root)):
                with self.assertRaises(HTTPException) as error:
                    app.resolve_model_path("model.gguf")
                self.assertEqual(error.exception.status_code, 400)

    def test_hmac_auth_still_checks_raw_body(self):
        body = b'{"prompt":"hello","diagnostics":true}'
        signature = hmac.new(b"secret", body, hashlib.sha256).hexdigest()
        scope = {"type": "http", "headers": [(b"x-hmac-signature", signature.encode())], "_cached_body": body}
        with patch.object(app, "HMAC_SECRET", "secret"), patch.object(app, "HMAC_SECRET_FILE", Path("/missing-hmac-secret")):
            app.verify_hmac(Request(scope))
            scope["_cached_body"] = body + b" "
            with self.assertRaises(HTTPException) as error:
                app.verify_hmac(Request(scope))
        self.assertEqual(error.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
