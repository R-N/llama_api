"""Model Hub (MODEL_HUB_URL) decides which GGUF models this service serves.

Model files live in the Hub weights store (`HUB_DATA/weights/<project>/<kind>/<id>`), mounted
read-only at `LLAMA_MODEL_DIR`. The Hub catalog lists each model as `kind = "llm"` with an ID
starting `MODEL_HUB_PREFIX` and `metadata` {file, ...}. A model whose effective mode is `local`
or `both` is served. Without MODEL_HUB_URL every file in the model directory is served, as before.
"""
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

log = logging.getLogger("llama_api.model_hub")

URL = os.getenv("MODEL_HUB_URL", "").rstrip("/")
TOKEN = os.getenv("MODEL_HUB_TOKEN", "")
PREFIX = os.getenv("MODEL_HUB_PREFIX", "helpdesk-llm-")
SYNC_S = int(os.getenv("MODEL_HUB_SYNC_S", 300))
CACHE_FILE = Path(os.getenv("MODEL_HUB_CACHE_FILE") or (Path(tempfile.gettempdir()) / "model-hub-catalog.json"))

# {file: catalog entry}; None until the Hub (or the saved copy of its catalog) has answered.
_models = None
_lock = threading.Lock()


def enabled(entry):
    return entry.get("effective_mode") in ("local", "both")


def _select(catalog):
    return {m["metadata"]["file"]: m for m in catalog
            if m.get("kind") == "llm" and m["id"].startswith(PREFIX) and (m.get("metadata") or {}).get("file")}


def fetch():
    request = Request(URL + "/api/models", headers={"Authorization": f"Bearer {TOKEN}"})
    with urlopen(request, timeout=15) as response:
        return _select(json.load(response))


def _save(models):
    temp = None
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=CACHE_FILE.parent,
                                         prefix=".catalog-", delete=False) as handle:
            json.dump(models, handle)
            temp = Path(handle.name)
        os.replace(temp, CACHE_FILE)
    except OSError as exc:
        log.warning("Cannot save Model Hub catalog: %s", exc)
        if temp is not None:
            try:
                temp.unlink()
            except OSError:
                pass


def file_for(name):
    """A request names a model by file or by its Hub key."""
    with _lock:
        models = _models or {}
    return next((file for file, m in models.items() if m.get("key") == name), name)


def refusal(file):
    """Why the Hub does not let this file be served, or None when it may be."""
    if not URL:
        return None
    with _lock:
        models = _models
    if models is None:
        return "Model Hub catalog not loaded yet"
    if file not in models:
        return "Model not managed by Model Hub"
    if not enabled(models[file]):
        return "Model disabled in Model Hub"
    return None


def sync(on_change):
    """Refresh the catalog (falling back to the saved copy); call on_change when the enabled set shrank."""
    global _models
    try:
        models = fetch()
    except (OSError, ValueError, KeyError) as exc:
        with _lock:
            known = _models
        if known is not None:
            log.warning("Model Hub unreachable, keeping its last catalog: %s", exc)
            return
        try:
            models = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            log.warning("Model Hub unreachable, using its saved catalog: %s", exc)
        except (OSError, ValueError):
            log.warning("Model Hub unreachable and no saved catalog; serving nothing: %s", exc)
            return
    else:
        _save(models)
    with _lock:
        before = {f for f, m in (_models or {}).items() if enabled(m)}
        _models = models
    now = {f for f, m in models.items() if enabled(m)}
    if before - now:
        on_change()


def start(on_change):
    if not URL:
        return

    def loop():
        while True:
            try:
                sync(on_change)
            except Exception:
                log.exception("Model Hub sync failed")
            time.sleep(SYNC_S)

    threading.Thread(target=loop, name="model-hub", daemon=True).start()
