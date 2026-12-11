"""Chat with MarginPilot in the terminal. Conversations are saved in Postgres and can be resumed.

Usage: uv run --env-file .env python -m marginpilot.cli [--role analyst] [--thread ID]
"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver

from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings

RECURSION_LIMIT = 40


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=["viewer", "analyst", "approver"], default="analyst")
    parser.add_argument("--thread", default=uuid.uuid4().hex[:8], help="resume a conversation by its id")
    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread}, "recursion_limit": RECURSION_LIMIT}

    with PostgresSaver.from_conn_string(get_settings().database_url) as checkpointer:
        checkpointer.setup()
        graph = build_graph().compile(checkpointer=checkpointer)
        print(f"MarginPilot | thread {args.thread} | role {args.role} | empty line to quit")
        while question := input("\nyou> ").strip():
            inputs = {"messages": [HumanMessage(question)], "role": args.role}
            for update in graph.stream(inputs, config, stream_mode="updates"):
                _show_progress(update)
            print(f"\nmarginpilot> {graph.get_state(config).values['messages'][-1].text}")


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
