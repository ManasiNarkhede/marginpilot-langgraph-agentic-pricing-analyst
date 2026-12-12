"""Run the evaluation suite against the real models and data and write a markdown report.

Needs Postgres with the data and knowledge store loaded, and the OpenRouter key and model ids in .env.
Usage: uv run --env-file .env python -m marginpilot.evaluation.run [--only id,id] [--out docs/eval_report.md]
"""

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from marginpilot.agent.events import final_event, progress_events
from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings
from marginpilot.evaluation.cases import Case, load_cases
from marginpilot.evaluation.expectations import expected_values
from marginpilot.evaluation.scoring import Run, render_report, score, summarize

MAX_PAUSES = 3
PROCEED = "Use reasonable defaults and continue."
RECURSION_LIMIT = 40


def run_case(graph, case: Case, run_id: str) -> Run:
    """Run one case in its own thread. Clarifications are answered from the case; report drafts are recorded,
    then rejected so nothing is published."""
    config = {
        "configurable": {"thread_id": f"eval-{run_id}-{case.id}"},
        "recursion_limit": RECURSION_LIMIT,
        "tags": ["eval", case.category],
        "metadata": {"eval_run": run_id, "eval_case": case.id},
    }
    run, started = Run(), time.perf_counter()
    payload = {"messages": [HumanMessage(case.question)], "role": case.role, "user_id": "eval"}
    try:
        for _ in range(MAX_PAUSES + 1):
            for update in graph.stream(payload, config, stream_mode="updates"):
                for event in progress_events(update):
                    _record(run, event)
            final = final_event(graph.get_state(config))
            if final["type"] == "answer":
                if not run.answer:  # a report draft recorded below takes precedence over "not published"
                    run.answer, run.grounding = final["text"], final["grounding"]
                break
            request = final["request"]
            run.interrupts.append(request["type"])
            if request["type"] == "clarify":
                payload = Command(resume=case.clarify_answer or PROCEED)
            else:
                run.answer, run.grounding = request["preview"], {"ok": request["grounded"]}
                payload = Command(resume={"action": "reject"})
        run.tokens = graph.get_state(config).values.get("turn_tokens", 0)
    except Exception as e:  # a failed case is a result, not a crash of the whole run
        run.error = f"{type(e).__name__}: {e}"
    run.latency_s = time.perf_counter() - started
    return run


def _record(run: Run, event: dict) -> None:
    match event["type"]:
        case "route":
            run.intent = event["intent"]
        case "tool_call":
            run.tools_called.append(event["name"])
        case "tool_result":
            run.tools_returned.append(event["tool"])
        case "validator":
            run.replans += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=Path("eval/cases.yaml"))
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--out", type=Path, default=Path("docs/eval_report.md"))
    args = parser.parse_args()

    settings = get_settings()
    cases = load_cases(args.cases)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.id in wanted]
    expected = expected_values()
    graph = build_graph().compile(checkpointer=InMemorySaver(), store=InMemoryStore())
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    results = []
    for i, case in enumerate(cases, 1):
        result = score(case, run_case(graph, case, run_id), expected)
        results.append(result)
        status = "pass" if result.passed else f"FAIL {', '.join(result.failed_checks)}"
        print(f"[{i}/{len(cases)}] {case.id:<16} {result.run.latency_s:5.1f}s  {status}")

    summary = summarize(results, settings.llm_price_per_mtok)
    meta = {
        "Run": run_id,
        "Router": settings.llm_router_model,
        "Analyst": settings.llm_analyst_model,
        "Fallback": settings.llm_fallback_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(results, summary, meta), encoding="utf-8")
    print(f"\nTask success {summary['task_success']:.0%} of {summary['cases']} cases. Report: {args.out}")


if __name__ == "__main__":
    main()
