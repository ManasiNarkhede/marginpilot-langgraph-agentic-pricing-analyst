"""Graph behaviour with a scripted chat model: tool loop, results, persistence and role filtering."""

import uuid

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from marginpilot import warehouse
from marginpilot.agent.graph import build_graph
from marginpilot.config import get_settings


class ScriptedModel(BaseChatModel):
    """Returns pre-written replies in order and records what it was shown."""

    replies: list[AIMessage]
    seen: list[list] = []
    bound: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}", "type": "tool_call"}])


@pytest.fixture
def run(monkeypatch, sales_eur):
    monkeypatch.setattr(warehouse, "load_sales", lambda *a, **k: sales_eur[sales_eur.region_id == "EU-W"])

    def start(model: ScriptedModel, role: str = "analyst"):
        graph = build_graph(model.bind_tools).compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t1"}, "recursion_limit": 10}

        def ask(question: str) -> dict:
            return graph.invoke({"messages": [HumanMessage(question)], "role": role}, config)

        return ask

    return start


def test_tool_loop_collects_results_and_answers(run):
    model = ScriptedModel(
        replies=[
            tool_call("margin_bridge", {"base_period": "2024Q3", "current_period": "2025Q3"}),
            AIMessage("Margin fell, mainly from mix."),
        ]
    )
    state = run(model)("Why did EU-W margin fall?")

    assert state["messages"][-1].content == "Margin fell, mainly from mix."
    assert [r["tool"] for r in state["results"]] == ["margin_bridge"]
    second_call = model.seen[1]
    assert isinstance(second_call[-1], ToolMessage)
    assert second_call[-1].content.startswith(f"[{state['results'][0]['id']}]")


def test_conversation_persists_across_turns(run):
    model = ScriptedModel(replies=[AIMessage("First answer."), AIMessage("Second answer.")])
    ask = run(model)
    ask("First question")
    state = ask("Second question")

    assert [m.content for m in state["messages"]] == [
        "First question",
        "First answer.",
        "Second question",
        "Second answer.",
    ]
    assert len(model.seen[1]) == 4  # system prompt + the three earlier messages


def test_postgres_checkpointer_resumes_a_thread(db):
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex}"}}
    with PostgresSaver.from_conn_string(get_settings().database_url) as checkpointer:
        checkpointer.setup()
        first = ScriptedModel(replies=[AIMessage("Saved.")])
        build_graph(first.bind_tools).compile(checkpointer=checkpointer).invoke(
            {"messages": [HumanMessage("Remember this")], "role": "analyst"}, config
        )
        second = ScriptedModel(replies=[AIMessage("Resumed.")])
        state = (
            build_graph(second.bind_tools)
            .compile(checkpointer=checkpointer)
            .invoke({"messages": [HumanMessage("Still there?")], "role": "analyst"}, config)
        )
    assert [m.content for m in state["messages"]][:2] == ["Remember this", "Saved."]


def test_viewer_is_not_offered_cost_tools(run):
    model = ScriptedModel(replies=[AIMessage("I can only show aggregated sales.")])
    run(model, role="viewer")("Show unit cost by SKU")
    assert "margin_bridge" not in model.bound
    assert {"get_schema", "run_sql", "check_data_quality"} <= set(model.bound)
