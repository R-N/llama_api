"""Model Hub (MODEL_HUB_URL) decides which GGUF models this service serves and fetches the enabled ones.

The Hub catalog lists each model as `kind = "llm"` with an ID starting `MODEL_HUB_PREFIX` and
`metadata` {file, repo, size, sha256}. A model whose effective mode is `local` or `both` is
served and, when missing from the model directory, downloaded from Hugging Face and verified.
Without MODEL_HUB_URL every file in the model directory is served, as before.
"""
import fcntl
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

log = logging.getLogger("llama_api.model_hub")

URL = os.getenv("MODEL_HUB_URL", "").rstrip("/")
TOKEN = os.getenv("MODEL_HUB_TOKEN", "")
PREFIX = os.getenv("MODEL_HUB_PREFIX", "helpdesk-llm-")
SYNC_S = int(os.getenv("MODEL_HUB_SYNC_S", 300))
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
SAVED = ".model-hub.json"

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


def download(model_dir, entry):
    """Fetch one model to `model_dir`; a lock keeps services sharing the directory from fetching it twice."""
    meta = entry["metadata"]
    file, size, digest = meta["file"], meta.get("size"), meta.get("sha256")
    if os.path.basename(file) != file or not meta.get("repo") or not size or not digest:
        log.warning("Model Hub entry %s has no usable repo/file/size/sha256; not downloading", entry["id"])
        return
    path = Path(model_dir) / file
    with open(path.with_name(f".{file}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return
        part = path.with_name(file + ".part")
        url = f"{HF_ENDPOINT}/{quote(meta['repo'])}/resolve/main/{quote(file)}"
        log.info("Downloading %s from %s", file, url)
        h = hashlib.sha256()
        # ponytail: no resume; an interrupted multi-GB fetch restarts. Add Range requests if that hurts.
        with urlopen(url, timeout=60) as response, part.open("wb") as out:
            while chunk := response.read(1 << 20):
                h.update(chunk)
                out.write(chunk)
        if part.stat().st_size != size or h.hexdigest() != digest:
            part.unlink()
            raise ValueError(f"{file} does not match the size and SHA-256 in Model Hub")
        os.replace(part, path)
        log.info("Downloaded %s", file)


def sync(model_dir, on_change):
    """Refresh the catalog (falling back to the saved copy), call on_change when the enabled set changed, fetch what is missing."""
    global _models
    saved = Path(model_dir) / SAVED
    try:
        models = fetch()
        saved.write_text(json.dumps(models))
    except (OSError, ValueError, KeyError) as exc:
        with _lock:
            known = _models
        if known is not None:
            log.warning("Model Hub unreachable, keeping its last catalog: %s", exc)
            return
        try:
            models = json.loads(saved.read_text())
            log.warning("Model Hub unreachable, using its saved catalog: %s", exc)
        except (OSError, ValueError):
            log.warning("Model Hub unreachable and no saved catalog; serving nothing: %s", exc)
            return
    with _lock:
        before = {f for f, m in (_models or {}).items() if enabled(m)}
        _models = models
    now = {f for f, m in models.items() if enabled(m)}
    if before - now:
        on_change()
    for file in sorted(now):
        try:
            download(model_dir, models[file])
        except (OSError, ValueError) as exc:
            log.warning("Cannot fetch %s: %s", file, exc)


def start(model_dir, on_change):
    if not URL:
        return

    def loop():
        while True:
            try:
                sync(model_dir, on_change)
            except Exception:
                log.exception("Model Hub sync failed")
            time.sleep(SYNC_S)

    threading.Thread(target=loop, name="model-hub", daemon=True).start()
