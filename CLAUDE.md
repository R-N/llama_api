# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

FastAPI service wrapping `llama-cpp-python` to serve text generation from local GGUF models. Single `POST /generate` endpoint. Built for an Indonesian IT-support helpdesk use case (role prompts in Bahasa Indonesia under `assets/roles/`).

## Commands

```bash
# Run locally (loads .env, serves on 0.0.0.0:8000)
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 8000

# Install deps
pip install -r requirements.txt

# Docker build (multi-stage; runs setup.sh in builder)
docker build -t llama_api .

# Docker run — entrypoint.sh rsyncs /mnt/src -> /app, reinstalls deps, starts uvicorn.
# Mount source at /mnt/src and provide models/ + assets/ volumes.
```

No test suite, linter, or CI exists. No `pyproject.toml` / lockfile — deps pinned only in `requirements.txt`.

## Architecture

Three Python files, no package structure:

- **`app.py`** — FastAPI app. Endpoint flow:
  1. `cache_body` middleware stashes raw request body in `request.scope["_cached_body"]` so HMAC can verify it (FastAPI consumes the body otherwise).
  2. `verify_hmac` dependency — if `HMAC_SECRET` set, requires `X-HMAC-SIGNATURE` header = HMAC-SHA256 of raw body. **No-op when secret empty** (logs a warning at startup, does not block).
  3. `resolve_model_path` — `os.path.basename` + `commonpath` check confines the requested model to `MODEL_DIR` (blocks `../` traversal); searches weights-store subdirectories by filename and rejects symlinks or ambiguous names.
  4. `load_model` — async wrapper over `@lru_cache(MODEL_CACHE_SIZE)`, guarded by `_load_lock` so concurrent first-time requests don't double-load.
  5. `generate_async` — runs blocking `llm()` in executor, serialized per model via `_model_locks` (llama-cpp not thread-safe per context). Retries empty output up to `MAX_GEN_RETRIES`. Clamps `max_tokens` to `MAX_TOKENS_LIMIT`.
  6. Returns `{"response": <text>}`. Errors log full detail, return generic messages (404 model / 500 generic).

Also: `GET /health` liveness endpoint.

- **`prompt.py`** — `PromptBuilder` + `ChatEntry` (pydantic: `senderId`, `message`). Builds prompt when request has no `prompt` field. `role` arg is a file path OR literal string (file reads cached via `lru_cache`). Three formats: `get_qwen_prompt` (ChatML `<|im_start|>` — the one `/generate` uses), `get_chatml_prompt` (message dict list), `get_plain_prompt` (Indonesian labels). Chat entries accessed via `_entry_fields` (accepts `ChatEntry` or dict; `senderId` truthy = `user`). Prompt text is `dedent`ed — no source-indentation leaking into tokens.

- **`model_hub.py`** — optional Model Hub client (`MODEL_HUB_URL`). Startup thread refreshes the Hub catalog every `MODEL_HUB_SYNC_S`, keeps `helpdesk-llm-*` `kind=llm` entries, saves the catalog to `MODEL_HUB_CACHE_FILE`, clears the model cache when one is turned off. Model files come from the Hub weights store mounted read-only at `LLAMA_MODEL_DIR` (no Hugging Face downloads). `/generate` maps a Hub `key` to its file and returns 403 for a model the Hub does not enable. Unset URL = old behaviour.

- **`assets/roles/`** — `reply.txt` (default role, set via `ROLE_FILE`), `query.txt`. System-prompt text, Bahasa Indonesia.

## Config (env vars / `.env`)

Generation params all read from env per-request inside `generate_async`, not at startup — so `.env` changes take effect on next request without restart (except model loading).

| Var | Default | Note |
|-----|---------|------|
| `LLAMA_MODEL_DIR` | `models` | dir holding `.gguf` files; requests confined here (path-traversal blocked) |
| `LLAMA_DEFAULT_MODEL_NAME` | DeepSeek-R1 Qwen 1.5b GGUF | |
| `CHAT_FORMAT` | `None` | passed to `Llama(chat_format=)` |
| `HMAC_SECRET` | empty | empty disables auth (warning logged, startup not blocked) |
| `ROLE_FILE` | `./assets/roles/reply.txt` | |
| `N_CTX` | 2048 (`.env`: 4096) | context window |
| `MAX_TOKENS` | 512 (`.env`: 1024) | default, clamped to `MAX_TOKENS_LIMIT` |
| `MAX_TOKENS_LIMIT` | 4096 | hard cap on requested `max_tokens` |
| `MODEL_CACHE_SIZE` | 2 | number of `Llama` instances kept in `lru_cache` |
| `MAX_GEN_RETRIES` | 3 | retry cap for empty output (prevents hang) |
| `LOG_LEVEL` | `INFO` | logging level |
| `STOP_TOKENS` | — | JSON list or comma-separated |
| `TEMPERATURE` `TOP_K` `TOP_P` `REPEAT_PENALTY` `FREQUENCY_PENALTY` `PRESENCE_PENALTY` | 0.8 / 40 / 0.95 / 1.1 / 0.0 / 0.0 | |

`.env` `LLAMA_MODEL_DIR` is a Windows path (`D:\...`) — adjust for local/container.

## Request shape

`POST /generate` body (all optional): `prompt`, `model`, `stop_tokens`, `max_tokens`, `chat_format`, `role`, `chat_history`, `article`. Per-request value overrides env default. If `prompt` omitted, `PromptBuilder.get_qwen_prompt` builds it from `role` + `article` + `chat_history`.

## Gotchas

- Models are **not** in the repo (`.gitignore`); mount the Model Hub weights store at `MODEL_DIR`.
- `setup.sh` / `entrypoint.sh` are CRLF-sensitive — Dockerfile runs `dos2unix`. Keep LF.
- `entrypoint.sh` deletes everything in `/app` except `venv`/`models`/`assets` then rsyncs from `/mnt/src`.
- Empty `HMAC_SECRET` disables auth — logs a startup warning but does not block. `.env` ships empty (dev default).
- Debug `print()`s replaced by `logging` (`LOG_LEVEL` env).
- `.dockerignore` excludes `.env`/`models/`/`.git` from the build context — Dockerfile builder stage does `COPY . ./`, so without it secrets and model weights get baked into image layers.
