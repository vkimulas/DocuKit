from __future__ import annotations

import json

from ..llm import LLM, LLMError
from ..models import AnalysisState


class BaseAgent:
    """Каждый агент: детерминированные правила (всегда) + LLM-проход (если есть ключ).

    Правила дают воспроизводимость и работу офлайн, LLM — понимание смысла.
    Ошибка LLM никогда не роняет пайплайн: агент логирует её и продолжает.
    """

    name = "base"
    role = ""

    def __init__(self, llm: LLM):
        self.llm = llm

    def run(self, state: AnalysisState) -> AnalysisState:
        before = len(state.issues)
        self.run_rules(state)
        if self.llm.enabled:
            checkpoint = len(state.issues)
            try:
                self.run_llm(state)
                state.log(f"[{self.name}] LLM-проход завершён")
            except (LLMError, ValueError, TypeError, AttributeError, KeyError) as e:
                # Preserve valid findings from earlier successful batches.
                state.log(f"[{self.name}] LLM-проход пропущен: {type(e).__name__}")
        state.log(f"[{self.name}] найдено замечаний: {len(state.issues) - before}")
        return state

    def run_rules(self, state: AnalysisState) -> None:  # pragma: no cover
        pass

    def run_llm(self, state: AnalysisState) -> None:  # pragma: no cover
        pass

    @staticmethod
    def reqs_block(state: AnalysisState, limit: int | None = None) -> str:
        return "\n".join(f"{r.id}: {r.text}" for r in state.requirements[:limit])

    @staticmethod
    def dumps(x) -> str:
        return json.dumps(x, ensure_ascii=False)
