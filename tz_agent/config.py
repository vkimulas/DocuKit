"""Настройки через переменные окружения (.env).

Работает с любым OpenAI-совместимым API: OpenAI, OpenRouter, Anthropic (OpenAI-compatible endpoint),
Groq, локальные Ollama/vLLM/LM Studio. Без ключа агент работает в офлайн-режиме (правила + эвристики).
"""
import os
from dataclasses import dataclass
from .profile import P
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv  # опционально
    load_dotenv()
except Exception:  # pragma: no cover
    pass


@dataclass
class Settings:
    api_key: str = os.getenv("LLM_API_KEY", "")
    base_url: str = os.getenv("LLM_BASE_URL", "") or None  # None -> api.openai.com
    model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    max_questions: int = int(os.getenv("MAX_QUESTIONS", str(P["max_questions"])))
    language: str = os.getenv("AGENT_LANGUAGE", "ru")  # ru | kk | en

    @property
    def llm_enabled(self) -> bool:
        return (bool(self.api_key) or urlparse(self.base_url or "").hostname in ("localhost", "127.0.0.1", "::1")) and os.getenv("FORCE_OFFLINE", "0") != "1"


settings = Settings()
