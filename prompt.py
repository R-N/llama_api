import os
from functools import lru_cache
from textwrap import dedent

from pydantic import BaseModel


class ChatEntry(BaseModel):
    senderId: object  # truthy -> user, falsy -> assistant
    message: str


@lru_cache(maxsize=32)
def _read_role_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _entry_fields(entry):
    """Accept ChatEntry, pydantic-like, or plain dict; return (senderId, message)."""
    if isinstance(entry, dict):
        return entry.get("senderId"), (entry.get("message") or "")
    return getattr(entry, "senderId", None), (getattr(entry, "message", "") or "")


class PromptBuilder:
    def __init__(self, role, article=None, chat_history=None):
        role = (role or "").strip()
        self.article = (article or "").strip()
        self.chat_history = chat_history or []

        if role and os.path.exists(role):
            self.role = _read_role_file(role)
        else:
            self.role = role

    def get_role(self, sender):
        return "user" if sender else "assistant"

    def build_system_part(self, article=None):
        system_parts = []
        if self.role:
            system_parts.append(self.role)
        if article:
            if system_parts:
                system_parts.append("-------")
            system_parts.append(dedent(f"""\
                ### Artikel:
                {article}"""))
        return system_parts

    def get_chatml_prompt(self, article=None, chat_history=None):
        article = article or self.article
        chat_history = chat_history or self.chat_history

        messages = []
        system_parts = self.build_system_part(article)
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})

        for entry in chat_history:
            sender, message = _entry_fields(entry)
            messages.append({"role": self.get_role(sender), "content": message.strip()})

        return messages

    def get_qwen_prompt(self, article=None, chat_history=None):
        article = self.article if article is None else article
        chat_history = self.chat_history if chat_history is None else chat_history

        history = []
        for entry in chat_history:
            sender, message = _entry_fields(entry)
            history.append(
                f"<|im_start|>{self.get_role(sender)}\n{message.strip()}\n<|im_end|>"
            )

        system_parts = self.build_system_part(article)
        if system_parts:
            system_parts = ["<|im_start|>system", *system_parts, "<|im_end|>"]

        return "\n\n".join([
            "\n".join(system_parts),
            "\n".join(history),
            "<|im_start|>assistant",
        ])

    def fit_qwen_prompt(self, tokenize, budget, *, article=None, chat_history=None):
        """Keep role and latest question, then article, then as much recent history as fits."""
        article = (article if article is not None else self.article).strip()
        history = chat_history if chat_history is not None else self.chat_history

        def encode(excerpt, rows):
            # Explicit values, including an empty excerpt or history, must not fall back.
            prompt = self.get_qwen_prompt(article=excerpt, chat_history=rows)
            return tokenize(prompt)

        full = encode(article, history)
        if len(full) <= budget:
            return full, len(history), False

        # When trimming, don't strand the latest user question behind a trailing assistant turn.
        end = next((i for i in range(len(history), 0, -1) if _entry_fields(history[i - 1])[0]), len(history))
        start = max(0, end - 1)
        latest = history[start:end]
        minimum = encode("", latest)
        if len(minimum) > budget:
            raise ValueError("Role and latest message exceed the prompt budget")

        tokens = encode(article, latest)
        if len(tokens) > budget:
            # ponytail: keep a prefix of long articles; use passage retrieval if eval shows tail misses.
            low, high = 0, len(article)
            tokens = minimum
            excerpt = ""
            while high - low > 1:
                mid = (low + high) // 2
                candidate = article[:mid].rstrip()
                encoded = encode(candidate, latest)
                if len(encoded) <= budget:
                    low, excerpt, tokens = mid, candidate, encoded
                else:
                    high = mid
            if not excerpt:
                raise ValueError("No article evidence fits the prompt budget")
        else:
            excerpt = article

        while start > 0:
            # Keep complete turns: do not prepend a reply without its question.
            previous = start - 1
            if not _entry_fields(history[previous])[0]:
                while previous >= 0 and not _entry_fields(history[previous])[0]:
                    previous -= 1
                if previous < 0:
                    break
            encoded = encode(excerpt, history[previous:end])
            if len(encoded) > budget:
                break
            start, tokens = previous, encoded
        return tokens, end - start, excerpt != article

    def get_plain_prompt(self, article=None, chat_history=None):
        article = article or self.article
        chat_history = chat_history or self.chat_history

        history = []
        for entry in chat_history:
            sender, message = _entry_fields(entry)
            history.append(f"### {self.get_role(sender)}:\n{message.strip()}")
        if history:
            history = ["## Riwayat percakapan:", *history]

        system_parts = self.build_system_part(article)
        if system_parts:
            system_parts = ["## Peran:", *system_parts]

        return "\n\n".join([
            "\n".join(system_parts),
            "\n".join(history),
            "### Jawaban IT Support:",
        ])
