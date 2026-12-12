# AGENTS.md

Guidance for AI coding agents working in this repo. See [CLAUDE.md](./CLAUDE.md) for the full architecture, config, and gotchas — this file is the short brief.

## What this is

FastAPI service wrapping `llama-cpp-python` for local GGUF text generation. Single `POST /generate` endpoint. Indonesian IT-support helpdesk use case. Three files: `app.py`, `prompt.py`, plus role text in `assets/roles/`.

## Run / build

```bash
python app.py                                  # local, reads .env, port 8000
uvicorn app:app --host 0.0.0.0 --port 8000
pip install -r requirements.txt
docker build -t llama_api .
```

No tests, no linter, no CI. Verify changes by starting the server and hitting `/generate`.

## Conventions

- Keep dependencies in `requirements.txt` (no lockfile / pyproject).
- `setup.sh` and `entrypoint.sh` must stay **LF** line endings (Docker runs `dos2unix`; CRLF breaks the shebang).
- Generation params are read from env **per request** inside `generate_async` — add new tunables there, not at startup.
- Don't commit `.gguf` models (gitignored). Don't put real secrets in `.env`.

## Watch out

- Empty `HMAC_SECRET` disables auth (logs a warning, does not block startup).
- `generate_async` retries empty output up to `MAX_GEN_RETRIES`, serialized per model via `_model_locks` (llama-cpp isn't thread-safe per context). `max_tokens` clamped to `MAX_TOKENS_LIMIT`.
- Requested model name is confined to `MODEL_DIR` (`resolve_model_path`) — don't reintroduce raw `os.path.join` on user input.
- `entrypoint.sh` deletes everything in `/app` except `venv`/`models`/`assets`, then rsyncs from `/mnt/src`.
- Use `logging` (`LOG_LEVEL`), not `print`.
