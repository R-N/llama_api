import os
import hmac
import hashlib
import asyncio
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from llama_cpp import Llama
from dotenv import load_dotenv

from prompt import PromptBuilder, ChatEntry

load_dotenv()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("llama_api")

app = FastAPI()

# --- Environment ---------------------------------------------------------
MODEL_DIR = os.path.abspath(os.getenv("LLAMA_MODEL_DIR", "models"))
DEFAULT_MODEL_NAME = os.getenv(
    "LLAMA_DEFAULT_MODEL_NAME",
    "DeepSeek-R1-Strategy-Qwen-2.5-1.5b-Unstructured-To-Structured.Q6_K.gguf",
)
DEFAULT_CHAT_FORMAT = os.getenv("CHAT_FORMAT") or None
HMAC_SECRET = os.getenv("HMAC_SECRET") or ""
HMAC_SECRET_FILE = Path(os.getenv("HELPDESK_LLM_SECRET_FILE") or "/var/lib/helpdesk-llm/hmac-secret")
ROLE_FILE = os.getenv("ROLE_FILE", "./assets/roles/reply.txt")

MODEL_CACHE_SIZE = int(os.getenv("MODEL_CACHE_SIZE", 2))
MAX_GEN_RETRIES = int(os.getenv("MAX_GEN_RETRIES", 3))
MAX_TOKENS_LIMIT = int(os.getenv("MAX_TOKENS_LIMIT", 4096))

if not HMAC_SECRET and not HMAC_SECRET_FILE.exists():
    logger.warning("No HMAC secret configured — running WITHOUT authentication.")

PROMPT_BUILDER = PromptBuilder(role=ROLE_FILE)

# Per-model locks: llama-cpp is not safe for concurrent calls on one context.
_model_locks: dict[str, asyncio.Lock] = {}
_load_lock = asyncio.Lock()


class PromptRequest(BaseModel):
    prompt: Optional[str] = None
    model: Optional[str] = None
    stop_tokens: Optional[list[str]] = None
    max_tokens: Optional[int] = Field(default=None, ge=1)
    chat_format: Optional[str] = None
    role: Optional[str] = None
    chat_history: Optional[list[ChatEntry]] = None
    article: Optional[str] = None
    evidence_id: Optional[str] = Field(default=None, max_length=256)


def verify_hmac(request: Request):
    try:
        secret = HMAC_SECRET_FILE.read_text(encoding="utf-8")
        if not secret:
            raise HTTPException(status_code=503, detail="HMAC secret file is empty")
    except FileNotFoundError:
        secret = HMAC_SECRET
    except (OSError, UnicodeError) as exc:
        raise HTTPException(status_code=503, detail="HMAC secret unavailable") from exc
    if not secret:
        return
    client_sig = request.headers.get("X-HMAC-SIGNATURE")
    if not client_sig:
        raise HTTPException(status_code=401, detail="Missing HMAC signature")

    body = request.scope.get("_cached_body")
    if body is None:
        raise HTTPException(status_code=400, detail="Request body unavailable")

    sig = hmac.new(
        secret.encode(), msg=body, digestmod=hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(sig.encode(), client_sig.encode()):
        raise HTTPException(status_code=403, detail="Invalid HMAC signature")


def resolve_model_path(model_name: str) -> str:
    """Resolve a model filename to a path confined within MODEL_DIR."""
    safe_name = os.path.basename(model_name or "")
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid model name")
    path = os.path.abspath(os.path.join(MODEL_DIR, safe_name))
    if os.path.commonpath([MODEL_DIR, path]) != MODEL_DIR:
        raise HTTPException(status_code=400, detail="Invalid model name")
    return path


@lru_cache(maxsize=MODEL_CACHE_SIZE)
def _load_model_cached(model_path: str, chat_format: Optional[str]) -> Llama:
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    return Llama(
        model_path=model_path,
        chat_format=chat_format,
        n_ctx=int(os.getenv("N_CTX", 2048)),
    )


async def load_model(model_path: str, chat_format: Optional[str]) -> Llama:
    # Serialize loads so two concurrent first-time requests don't double-load.
    async with _load_lock:
        return _load_model_cached(model_path, chat_format)


def parse_stop_tokens(raw_value: str) -> list[str]:
    if not raw_value:
        return []
    import json
    try:
        tokens = json.loads(raw_value)
        if isinstance(tokens, list):
            return [str(t) for t in tokens]
    except json.JSONDecodeError:
        pass
    return [t.strip() for t in raw_value.split(",") if t.strip()]


def completion_limit(requested):
    limit = requested if requested is not None else int(os.getenv("MAX_TOKENS", 512))
    return max(1, min(limit, MAX_TOKENS_LIMIT))


async def generate_async(llm, model_path, prompt, stop_tokens=None, max_tokens=None):
    loop = asyncio.get_running_loop()

    stop_tokens = (
        stop_tokens if stop_tokens is not None
        else parse_stop_tokens(os.getenv("STOP_TOKENS", ""))
    )
    kwargs = dict(
        max_tokens=completion_limit(max_tokens),
        temperature=float(os.getenv("TEMPERATURE", 0.8)),
        top_k=int(os.getenv("TOP_K", 40)),
        top_p=float(os.getenv("TOP_P", 0.95)),
        repeat_penalty=float(os.getenv("REPEAT_PENALTY", 1.1)),
        frequency_penalty=float(os.getenv("FREQUENCY_PENALTY", 0.0)),
        presence_penalty=float(os.getenv("PRESENCE_PENALTY", 0.0)),
        stop=stop_tokens or ["</s>"],
    )

    def run():
        r = llm(prompt, **kwargs)
        return r["choices"][0]["text"].strip()

    lock = _model_locks.setdefault(model_path, asyncio.Lock())
    response = ""
    async with lock:  # one inference at a time per model context
        for attempt in range(MAX_GEN_RETRIES):
            response = await loop.run_in_executor(None, run)
            if response:
                break
            logger.warning("Empty generation (attempt %d)", attempt + 1)
    return response


@app.middleware("http")
async def cache_body(request: Request, call_next):
    request.scope["_cached_body"] = await request.body()
    return await call_next(request)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/generate")
async def generate(request: Request, payload: PromptRequest, _=Depends(verify_hmac)):
    model_path = resolve_model_path(payload.model or DEFAULT_MODEL_NAME)
    chat_format = payload.chat_format or DEFAULT_CHAT_FORMAT

    try:
        llm = await load_model(model_path, chat_format)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model not found")
    except Exception:
        logger.exception("Model load failed")
        raise HTTPException(status_code=500, detail="Model load failed")

    prompt = payload.prompt
    max_tokens = completion_limit(payload.max_tokens)
    if not prompt:
        builder = PromptBuilder(payload.role) if payload.role else PROMPT_BUILDER
        context_size = llm.n_ctx()
        max_tokens = min(max_tokens, max(1, context_size // 2))
        budget = context_size - max_tokens
        try:
            prompt, history_rows, article_trimmed = builder.fit_qwen_prompt(
                lambda text: llm.tokenize(text.encode("utf-8"), special=True),
                budget,
                article=payload.article,
                chat_history=payload.chat_history,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if payload.evidence_id is not None:
            logger.info(
                "KB prompt evidence_id=%r prompt_tokens=%d prompt_budget=%d history_rows=%d article_trimmed=%s",
                payload.evidence_id, len(prompt), budget, history_rows, article_trimmed,
            )

    try:
        output = await generate_async(llm, model_path, prompt, payload.stop_tokens, max_tokens)
    except Exception:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed")

    if not output:
        raise HTTPException(status_code=502, detail=f"Model returned an empty reply {MAX_GEN_RETRIES} times")

    return JSONResponse({"response": output.strip()})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
