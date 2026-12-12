# llama_api

A small [FastAPI](https://fastapi.tiangolo.com/) service that serves text generation from local **GGUF** models via [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python). Exposes a single `POST /generate` endpoint, with optional HMAC request authentication and a prompt builder tuned for an Indonesian IT-support helpdesk.

## Features

- Local inference — no external API, runs any `.gguf` model.
- Model caching — up to 4 loaded models kept hot (`lru_cache`).
- Optional HMAC-SHA256 request signing.
- Built-in prompt builder (ChatML / Qwen, plain, message-list formats) with role + article + chat-history support.
- Generation parameters configurable via environment, overridable per request.

## Requirements

- Python 3.11
- A GGUF model file placed in the model directory (see config)

## Install

```bash
pip install -r requirements.txt
```

## Configure

Copy/create a `.env` file:

```env
LLAMA_MODEL_DIR=models
LLAMA_DEFAULT_MODEL_NAME=DeepSeek-R1-Strategy-Qwen-2.5-1.5b-Unstructured-To-Structured.Q6_K.gguf
HMAC_SECRET=
STOP_TOKENS=["</s>", "<|im_end|>", "<|endoftext|>", "Anda:"]
MAX_TOKENS=1024
N_CTX=4096
```

| Variable | Default | Description |
|----------|---------|-------------|
| `LLAMA_MODEL_DIR` | `models` | Directory containing `.gguf` files |
| `LLAMA_DEFAULT_MODEL_NAME` | DeepSeek-R1 Qwen 1.5b | Model used when request omits `model` |
| `CHAT_FORMAT` | `None` | Chat format passed to `llama-cpp` |
| `HMAC_SECRET` | _(empty)_ | Empty disables auth (warning logged) |
| `ROLE_FILE` | `./assets/roles/reply.txt` | Default system-role prompt file |
| `N_CTX` | `2048` | Context window |
| `MAX_TOKENS` | `512` | Default max generated tokens (clamped to `MAX_TOKENS_LIMIT`) |
| `MAX_TOKENS_LIMIT` | `4096` | Hard cap on requested `max_tokens` |
| `MODEL_CACHE_SIZE` | `2` | Loaded models kept in memory |
| `MAX_GEN_RETRIES` | `3` | Retry cap on empty output |
| `STOP_TOKENS` | — | JSON list or comma-separated |
| `TEMPERATURE` | `0.8` | |
| `TOP_K` | `40` | |
| `TOP_P` | `0.95` | |
| `REPEAT_PENALTY` | `1.1` | |
| `FREQUENCY_PENALTY` | `0.0` | |
| `PRESENCE_PENALTY` | `0.0` | |

> Note: model files are **not** included in the repo — drop your `.gguf` into `LLAMA_MODEL_DIR`.

## Run

```bash
python app.py
# or
uvicorn app:app --host 0.0.0.0 --port 8000
```

Server listens on `http://0.0.0.0:8000`.

> With empty `HMAC_SECRET`, auth is disabled (a warning is logged). Set a secret for production.

## API

### `GET /health`

Liveness probe. Returns `{"status": "ok"}`.


### `POST /generate`

All fields optional. If `prompt` is omitted, the service builds one from `role` + `article` + `chat_history`. It reserves generation space (up to half the context window), keeps the latest user message, and drops older turns or clips an oversized article to fit. It returns `422` if the role, latest message, and any required article evidence cannot fit.

| Field | Type | Description |
|-------|------|-------------|
| `prompt` | string | Raw prompt; bypasses the prompt builder |
| `model` | string | Model filename in `LLAMA_MODEL_DIR` |
| `stop_tokens` | string[] | Override stop tokens |
| `max_tokens` | int | Override max tokens |
| `chat_format` | string | Override chat format |
| `role` | string | System role — file path or literal text |
| `chat_history` | object[] | Entries with `senderId` (truthy = user) and `message` |
| `article` | string | Reference text injected into the system prompt |
| `evidence_id` | string | Optional source ID for prompt-budget logs; not sent to the model |
| `diagnostics` | boolean | Include generation diagnostics; defaults to false |

**Response:** `{"response": "<generated text>", "finish_reason": "stop"}`. The finish reason may also be `length` or null.

With `diagnostics: true`, the response additionally includes `diagnostics`: `model`, `prompt_tokens`, `output_tokens`, `history_rows`, `article_trimmed`, `queue_ms`, `inference_ms`, optional `first_token_ms`, and `finish_reason`. Queue time includes waiting for a worker and the model lock; inference time includes empty-output retries. First-token time measures the first emitted text of the successful attempt. Output tokens count the emitted text with the model tokenizer, excluding suppressed stop tokens. Raw prompts bypass history and article fitting, so report zero history rows and no article trimming.

Example:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Halo, apa kabar?"}'
```

### HMAC authentication

When `HMAC_SECRET` is set, every request must include an `X-HMAC-SIGNATURE` header equal to the hex HMAC-SHA256 of the **raw request body**:

```bash
SIG=$(printf '%s' "$BODY" | openssl dgst -sha256 -hmac "$HMAC_SECRET" | awk '{print $2}')
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -H "X-HMAC-SIGNATURE: $SIG" \
  -d "$BODY"
```

## Docker

Multi-stage build. The container entrypoint syncs source from `/mnt/src`, reinstalls dependencies, and starts uvicorn on port 8000.

```bash
docker build -t llama_api .
docker run -p 8000:8000 \
  -v /path/to/models:/app/models \
  -v /path/to/src:/mnt/src \
  llama_api
```

## License

See [LICENSE](./LICENSE).
