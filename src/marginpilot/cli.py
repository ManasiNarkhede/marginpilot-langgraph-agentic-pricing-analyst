"""Chat with MarginPilot in the terminal. Conversations and preferences are saved in Postgres.

Usage: uv run --env-file .env python -m marginpilot.cli [--user ID] [--role analyst] [--thread ID]
Open a paused thread with --role approver to approve its report.
"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command

from marginpilot.agent.events import final_event, progress_events
from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings

RECURSION_LIMIT = 40


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", default="local", help="whose saved preferences to use")
    parser.add_argument("--role", choices=["viewer", "analyst", "approver"], default="analyst")
    parser.add_argument("--thread", default=uuid.uuid4().hex[:8], help="resume a conversation by its id")
    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread}, "recursion_limit": RECURSION_LIMIT}
    database_url = get_settings().database_url

    with (
        PostgresSaver.from_conn_string(database_url) as checkpointer,
        PostgresStore.from_conn_string(database_url) as store,
    ):
        checkpointer.setup()
        store.setup()
        graph = build_graph().compile(checkpointer=checkpointer, store=store)
        print(
            f"MarginPilot | user {args.user} | role {args.role} | thread {args.thread} | empty line to quit"
        )

        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            _run(
                graph, Command(resume=_answer(final_event(snapshot)["request"], args.role)), config, args.role
            )
        while question := input("\nyou> ").strip():
            inputs = {"messages": [HumanMessage(question)], "role": args.role, "user_id": args.user}
            _run(graph, inputs, config, args.role)


def _run(graph, payload, config: dict, role: str) -> None:
    """Stream one turn, answering any pauses (clarification, report approval) until it finishes."""
    while True:
        for update in graph.stream(payload, config, stream_mode="updates"):
            for event in progress_events(update):
                _print_progress(event)
        final = final_event(graph.get_state(config))
        if final["type"] == "answer":
            print(f"\nmarginpilot> {final['text']}")
            return
        payload = Command(resume=_answer(final["request"], role))


def _answer(request: dict, role: str):
    if request["type"] == "clarify":
        print(f"\nmarginpilot asks> {request['question']}")
        return input("you> ").strip()

    print(f"\n--- report draft (numbers verified: {request['grounded']}) ---\n{request['preview']}\n---")
    choice = input("[a]pprove, [e]dit or [r]eject? ").strip().lower()[:1]
    if choice == "a":
        return {"action": "approve", "role": role}
    if choice == "e":
        return {"action": "revise", "comment": input("what should change? ").strip()}
    return {"action": "reject"}


def _print_progress(event: dict) -> None:
    match event["type"]:
        case "route":
            print(f"  route: {event['intent']}")
        case "tool_call":
            print(f"  -> {event['name']}({event['args']})")
        case "tool_result":
            print(f"  <- {event['id']} {event['tool']}")
        case "validator":
            print(f"  validator: unsupported {event['unsupported']}")


if __name__ == "__main__":
    main()
