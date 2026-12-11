"""Scripted chat models and helpers for driving the agent graph in tests without an LLM."""

import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from marginpilot.agent.graph import Models, Route, build_graph

GT1_BRIDGE = {"base_period": "2024Q3", "current_period": "2025Q3", "region": "EU-W", "segment": "Passenger"}


class ScriptedModel(BaseChatModel):
    """Plays back replies in order. A reply may be a function of the messages it is shown."""

    replies: list[Any]  # AIMessage or Callable[[messages], AIMessage]; Any avoids pydantic coercion
    seen: list[list] = []
    bindings: list[list[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bindings.append([getattr(t, "name", getattr(t, "__name__", str(t))) for t in tools])
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        reply = self.replies.pop(0)
        return ChatResult(generations=[ChatGeneration(message=reply(messages) if callable(reply) else reply)])


def route(intent: str, **fields) -> AIMessage:
    call = {"name": "Route", "args": {"intent": intent, **fields}, "id": "r", "type": "tool_call"}
    return AIMessage("", tool_calls=[call])


def call(name: str, args: dict) -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": name, "args": args, "id": f"c-{uuid.uuid4().hex[:6]}", "type": "tool_call"}]
    )


def cite(tool: str, section: str, key: str, label: str, column: str) -> Callable[[list], AIMessage]:
    """Answer quoting one value from the latest result of `tool`, with its id."""

    def reply(messages: list) -> AIMessage:
        message = next(m for m in reversed(messages) if isinstance(m, ToolMessage) and m.name == tool)
        row = {r[key]: r for r in message.artifact["rows"][section]}[label]
        return AIMessage(f"{label}: {row[column]:,.2f} [{message.artifact['id']}]")

    return reply


def gt1_answer() -> list:
    """Analyst replies: call the margin bridge for GT-1, then cite its mix effect."""
    return [call("margin_bridge", GT1_BRIDGE), cite("margin_bridge", "bridge", "item", "mix", "eur")]


def scripted_graph(router_replies: list, analyst_replies: list, checkpointer=None, store=None):
    """A compiled agent graph driven by scripted router and analyst models."""
    router = ScriptedModel(replies=router_replies)
    analyst = ScriptedModel(replies=analyst_replies)
    models = Models(analyst=analyst.bind_tools, router=lambda: router.with_structured_output(Route))
    graph = build_graph(models).compile(
        checkpointer=checkpointer or InMemorySaver(), store=store if store is not None else InMemoryStore()
    )
    return graph, analyst
