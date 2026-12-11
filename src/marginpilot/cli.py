"""Chat with MarginPilot in the terminal. Conversations are saved in Postgres and can be resumed.

Usage: uv run --env-file .env python -m marginpilot.cli [--role analyst] [--thread ID]
"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver

from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings

RECURSION_LIMIT = 30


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
                _show(update)


def _show(update: dict) -> None:
    for node, output in update.items():
        if node == "analyst":
            message = output["messages"][-1]
            for call in message.tool_calls:
                print(f"  -> {call['name']}({call['args']})")
            if not message.tool_calls:
                print(f"\nmarginpilot> {message.content}")
        elif node == "collect":
            for result in output["results"]:
                print(f"  <- {result['id']} {result['tool']}")


if __name__ == "__main__":
    main()
