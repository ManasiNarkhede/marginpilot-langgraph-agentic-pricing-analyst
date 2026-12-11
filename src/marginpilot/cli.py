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

        if pending := graph.get_state(config).interrupts:
            _run(graph, Command(resume=_answer(pending[0].value, args.role)), config, args.role)
        while question := input("\nyou> ").strip():
            inputs = {"messages": [HumanMessage(question)], "role": args.role, "user_id": args.user}
            _run(graph, inputs, config, args.role)


def _run(graph, payload, config: dict, role: str) -> None:
    """Stream one turn, answering any pauses (clarification, report approval) until it finishes."""
    while True:
        for update in graph.stream(payload, config, stream_mode="updates"):
            _show_progress(update)
        state = graph.get_state(config)
        if not state.interrupts:
            print(f"\nmarginpilot> {state.values['messages'][-1].text}")
            return
        payload = Command(resume=_answer(state.interrupts[0].value, role))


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


def _show_progress(update: dict) -> None:
    for node, output in update.items():
        if node == "router":
            print(f"  route: {output['route']['intent']}")
        elif node in ("analyst", "forecast"):
            for call in output["messages"][-1].tool_calls:
                print(f"  -> {call['name']}({call['args']})")
        elif node == "collect":
            for result in output["results"]:
                print(f"  <- {result['id']} {result['tool']}")
        elif node == "validate" and not output["grounding"]["ok"]:
            print(f"  validator: unsupported {output['grounding']['unsupported']}")


if __name__ == "__main__":
    main()
