import hashlib
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import model_hub

WEIGHTS = b"gguf weights"


def entry(name, mode, digest=hashlib.sha256(WEIGHTS).hexdigest()):
    return {"id": f"helpdesk-llm-{name}", "key": name, "kind": "llm", "effective_mode": mode,
            "metadata": {"file": f"{name}.gguf", "repo": "org/repo", "size": len(WEIGHTS), "sha256": digest}}


class ModelHubTest(unittest.TestCase):
    def setUp(self):
        self.catalog = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps(test.catalog).encode() if self.path == "/api/models" else WEIGHTS
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        root = f"http://127.0.0.1:{self.server.server_port}"
        self.dir = tempfile.TemporaryDirectory()
        for patcher in (patch.object(model_hub, "URL", root), patch.object(model_hub, "HF_ENDPOINT", root),
                        patch.object(model_hub, "_models", None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def test_serves_and_fetches_only_enabled_models(self):
        other = {**entry("audio", "local"), "id": "audio-llm-x"}
        self.catalog = [entry("on", "local"), entry("off", "off"), other]
        changes = []
        model_hub.sync(self.dir.name, lambda: changes.append(1))
        self.assertEqual((Path(self.dir.name) / "on.gguf").read_bytes(), WEIGHTS)
        self.assertFalse((Path(self.dir.name) / "off.gguf").exists())
        self.assertEqual(model_hub.file_for("on"), "on.gguf")
        self.assertIsNone(model_hub.refusal("on.gguf"))
        self.assertEqual(model_hub.refusal("off.gguf"), "Model disabled in Model Hub")
        self.assertEqual(model_hub.refusal("audio.gguf"), "Model not managed by Model Hub")
        self.assertEqual(changes, [])

        self.catalog = [entry("on", "off")]
        model_hub.sync(self.dir.name, lambda: changes.append(1))
        self.assertEqual(changes, [1])
        self.assertEqual(model_hub.refusal("on.gguf"), "Model disabled in Model Hub")

    def test_unreachable_hub_uses_saved_catalog(self):
        self.catalog = [entry("on", "local")]
        model_hub.sync(self.dir.name, lambda: None)
        model_hub._models = None
        with patch.object(model_hub, "URL", "http://127.0.0.1:1"):
            model_hub.sync(self.dir.name, lambda: None)
            self.assertIsNone(model_hub.refusal("on.gguf"))

    def test_corrupt_download_is_not_kept(self):
        self.catalog = [entry("bad", "local", digest="0" * 64)]
        model_hub.sync(self.dir.name, lambda: None)
        self.assertEqual([p.name for p in Path(self.dir.name).glob("bad.gguf*")], [])


if __name__ == "__main__":
    unittest.main()
