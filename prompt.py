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
        article = article or self.article
        chat_history = chat_history or self.chat_history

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
