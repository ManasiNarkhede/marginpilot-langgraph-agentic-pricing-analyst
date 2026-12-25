"""Run the evaluation suite against the real models and data and write a markdown report.

Needs Postgres with the data and knowledge store loaded, and the OpenRouter key and model ids in .env.
Usage: uv run --env-file .env python -m marginpilot.evaluation.run [--resume] [--only id,id]
With a daily request limit (e.g. a free tier), run with --resume each day until every case has run.
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from marginpilot import db
from marginpilot.agent.events import final_event, progress_events
from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings
from marginpilot.evaluation.cases import Case, load_cases
from marginpilot.evaluation.expectations import expected_values
from marginpilot.evaluation.scoring import Run, render_report, score, summarize

MAX_PAUSES = 3
# rate limit (e.g. a free tier's daily limit) or a model its provider no longer serves
PROVIDER_UNAVAILABLE = ("RateLimitError", "Error code: 429", "NotFoundError", "Error code: 404")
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
            run.rejected_figures += event["unsupported"] + event["unknown_citations"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=Path("eval/cases.yaml"))
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--out", type=Path, default=Path("docs/eval_report.md"))
    parser.add_argument("--results", type=Path, default=Path("eval/results.jsonl"), help="saved runs")
    parser.add_argument(
        "--resume", action="store_true", help="keep saved runs and run only the remaining cases"
    )
    parser.add_argument("--rerun", default="", help="comma-separated case ids to run again with --resume")
    parser.add_argument(
        "--max-cases", type=int, help="run at most this many cases now (spread a daily quota)"
    )
    args = parser.parse_args()

    settings = get_settings()
    try:  # without the database every case fails, and the agent's retries still spend model requests
        db.connect().close()
    except psycopg.OperationalError as e:
        raise SystemExit(f"Database not reachable, nothing run: {e}") from e
    cases = load_cases(args.cases)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.id in wanted]
    expected = expected_values()
    graph = build_graph().compile(checkpointer=InMemorySaver(), store=InMemoryStore())
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    rerun = set(filter(None, args.rerun.split(",")))
    runs, stopped = run_suite(
        graph,
        cases,
        expected,
        args.results,
        run_id,
        resume=args.resume,
        rerun=rerun,
        max_cases=args.max_cases,
    )
    results = [score(case, runs[case.id], expected) for case in cases if case.id in runs]
    summary = summarize(results, settings.llm_price_per_mtok)
    meta = {
        "Cases run": f"{len(results)} of {len(cases)}",
        "Router": settings.llm_router_model,
        "Analyst": settings.llm_analyst_model,
        "Fallback": settings.llm_fallback_model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_report(results, summary, meta), encoding="utf-8")
    if stopped:
        print(
            "\nStopped: the model provider is rate-limited or no longer serves the model. "
            "Run again later with --resume to continue."
        )
    if results:
        print(f"Task success {summary['task_success']:.0%} of {len(results)} cases run. Report: {args.out}")


def run_suite(
    graph,
    cases: list[Case],
    expected: dict,
    results_path: Path,
    run_id: str,
    resume: bool,
    rerun: set[str] | None = None,
    max_cases: int | None = None,
) -> tuple[dict[str, Run], bool]:
    """Run the cases, appending each finished run to results_path so a later --resume can continue.

    With resume, cases already saved are skipped unless they errored or are listed in rerun.
    max_cases limits how many cases run now (re-runs first), to leave part of a daily quota unused.
    Stops at the first rate-limit or model-not-found error without saving that case.
    Returns every saved run by case id, and whether the run stopped early.
    """
    if not resume:
        results_path.unlink(missing_ok=True)
    runs = load_runs(results_path)
    rerun = rerun or set()
    todo = [case for case in cases if case.id not in runs or runs[case.id].error or case.id in rerun]
    todo.sort(key=lambda case: case.id not in rerun)  # requested re-runs first; otherwise file order
    todo = todo[:max_cases] if max_cases is not None else todo
    for i, case in enumerate(todo, 1):
        run = run_case(graph, case, run_id)
        if run.error and any(marker in run.error for marker in PROVIDER_UNAVAILABLE):
            return runs, True
        runs[case.id] = run
        append_run(results_path, case.id, run)
        result = score(case, run, expected)
        status = "pass" if result.passed else f"FAIL {', '.join(result.failed_checks)}"
        print(f"[{i}/{len(todo)}] {case.id:<24} {run.latency_s:5.1f}s  {status}")
    return runs, False


def load_runs(path: Path) -> dict[str, Run]:
    """Saved runs by case id; a later line for the same case replaces an earlier one."""
    if not path.exists():
        return {}
    items = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {item["case"]: Run(**item["run"]) for item in items}


def append_run(path: Path, case_id: str, run: Run) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"case": case_id, "run": asdict(run)}) + "\n")


if __name__ == "__main__":
    main()
