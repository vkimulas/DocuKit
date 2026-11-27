"""CLI: python cli.py samples/sample_tz_fintech.md [--interactive] [--out report.md] [--json result.json]"""
import argparse
import json
import sys

from tz_agent import TZOrchestrator
from tz_agent.parsing import read_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Проверка качества ТЗ финтех-проекта")
    ap.add_argument("file")
    ap.add_argument("--interactive", "-i", action="store_true", help="ответить на уточняющие вопросы в консоли")
    ap.add_argument("--out", default="report.md")
    ap.add_argument("--json", default=None, help="сохранить полное состояние в JSON")
    a = ap.parse_args()

    orch = TZOrchestrator()
    state = orch.analyze(read_file(a.file))
    before = state.overall_score
    print(f"\nОценка ТЗ: {before}/100  ·  замечаний: {len(state.issues)}  ·  вопросов: {len(state.questions)}\n")

    final, improved = state, None
    if a.interactive and state.questions:
        answers = {}
        for q in state.questions:
            print(f"[{q.id}, приоритет {q.priority}] {q.text}")
            if q.options:
                print("   варианты: " + " / ".join(q.options))
            ans = input("   ответ (Enter — пропустить): ").strip()
            if ans:
                answers[q.id] = ans
        if answers:
            proposed, draft = orch.propose_answers(state, answers)
            print("Проект правок (проверьте до анализа):\n" + draft)
            if input("Подтвердить проект? [y/N]: ").strip().lower() == "y":
                state, final, improved = proposed, orch.analyze(draft), draft
                final.decisions = proposed.decisions
            else:
                print("Правки не подтверждены; сохранён исходный анализ.")
                improved = None
            print(f"\nПосле уточнений: {before} → {final.overall_score}")
            if improved is not None:
                with open("improved_tz.md", "w", encoding="utf-8") as f:
                    f.write(improved)
                print("Улучшенное ТЗ: improved_tz.md")

    report = orch.report(state) if final is state else orch.report(final, before)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Отчёт: {a.out}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(final.model_dump(mode="json"), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    sys.exit(main())
