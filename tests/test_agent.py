"""Graph behaviour with scripted models: routing, tools, forecasts, validation, budgets, memory."""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver

from marginpilot.agent import graph as agent_graph
from marginpilot.agent.graph import OUT_OF_SCOPE, Models, Route, build_graph
from marginpilot.config import Settings, get_settings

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


def route(intent: str, **scope) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": "Route", "args": {"intent": intent, **scope}, "id": "r", "type": "tool_call"}],
    )


def call(name: str, args: dict) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": f"call-{uuid.uuid4().hex[:6]}", "type": "tool_call"}],
    )


def cite(tool: str, section: str, key: str, label: str, column: str) -> Callable[[list], AIMessage]:
    """Answer quoting one value from the latest result of `tool`, with its id."""

    def reply(messages: list) -> AIMessage:
        message = next(m for m in reversed(messages) if isinstance(m, ToolMessage) and m.name == tool)
        row = {r[key]: r for r in message.artifact["rows"][section]}[label]
        return AIMessage(f"{label}: {row[column]:,.2f} [{message.artifact['id']}]")

    return reply


@pytest.fixture
def agent(memory_warehouse):
    def start(router_replies, analyst_replies, role="analyst", checkpointer=None):
        router = ScriptedModel(replies=router_replies)
        analyst = ScriptedModel(replies=analyst_replies)
        models = Models(analyst=analyst.bind_tools, router=lambda: router.with_structured_output(Route))
        graph = build_graph(models).compile(checkpointer=checkpointer or InMemorySaver())
        config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 30}

        def ask(question: str) -> dict:
            return graph.invoke({"messages": [HumanMessage(question)], "role": role}, config)

        return ask, analyst

    return start


def test_tool_loop_ends_with_a_grounded_answer(agent):
    ask, analyst = agent(
        [route("analysis")],
        [call("margin_bridge", GT1_BRIDGE), cite("margin_bridge", "bridge", "item", "mix", "eur")],
    )
    state = ask("Why did EU-W Passenger margin fall?")

    assert [r["tool"] for r in state["results"]] == ["margin_bridge"]
    assert state["messages"][-1].text.startswith("mix: -")
    assert state["grounding"]["ok"]
    assert state["replans"] == 0


def test_unsupported_number_triggers_one_replan(agent):
    ask, analyst = agent(
        [route("analysis")],
        [
            call("margin_bridge", GT1_BRIDGE),
            AIMessage("Margin fell 987,654.32 EUR."),
            cite("margin_bridge", "bridge", "item", "mix", "eur"),
        ],
    )
    state = ask("Why did margin fall?")

    assert state["replans"] == 1
    assert state["grounding"]["ok"]
    feedback = [m for m in state["messages"] if isinstance(m, HumanMessage) and m.name == "validator"]
    assert "987,654.32" in feedback[0].text


def test_answer_is_flagged_after_the_replan_budget(agent):
    wrong = AIMessage("Margin fell 987,654.32 EUR.")
    ask, _ = agent([route("analysis")], [wrong, wrong.model_copy(), wrong.model_copy()])
    state = ask("Why did margin fall?")

    assert not state["grounding"]["ok"]
    assert "could not be traced to a tool result: 987,654.32" in state["messages"][-1].text
    assert sum(isinstance(m, AIMessage) for m in state["messages"]) == 3


def test_out_of_scope_is_refused_without_the_analyst(agent):
    ask, analyst = agent([route("out_of_scope")], [])
    state = ask("Write me a poem about tyres")
    assert state["messages"][-1].text == OUT_OF_SCOPE
    assert analyst.seen == []


def test_forecast_is_dispatched_by_the_router(agent):
    ask, analyst = agent(
        [route("forecast", regions=["EU-W"], segments=["Passenger"], horizon_weeks=4)],
        [cite("forecast_demand", "forecast summary", "series", "EU-W|Passenger", "forecast_units")],
    )
    state = ask("Forecast Passenger demand in EU-W for 4 weeks")

    assert [r["tool"] for r in state["results"]] == ["forecast_demand"]
    assert len(analyst.seen) == 1  # the forecast ran before the analyst's first call
    assert state["grounding"]["ok"]


def test_tool_budget_forces_an_answer_without_tools(agent, monkeypatch):
    monkeypatch.setattr(agent_graph, "get_settings", lambda: Settings(_env_file=None, max_tool_calls=1))
    ask, analyst = agent(
        [route("analysis")], [call("check_data_quality", {}), AIMessage("Data issues were found.")]
    )
    ask("Is the data OK?")
    assert analyst.bindings[-1] == []
    assert "budget" in analyst.seen[-1][0].text


def test_conversation_persists_across_turns(agent):
    ask, analyst = agent(
        [route("analysis"), route("analysis")], [AIMessage("First answer."), AIMessage("Second answer.")]
    )
    ask("First question")
    state = ask("Second question")

    assert [m.text for m in state["messages"]] == [
        "First question",
        "First answer.",
        "Second question",
        "Second answer.",
    ]
    assert len(analyst.seen[1]) == 4  # system prompt + the three earlier messages


def test_viewer_is_not_offered_cost_tools(agent):
    ask, analyst = agent([route("analysis")], [AIMessage("I can only show aggregated sales.")], role="viewer")
    ask("Show unit cost by SKU")
    assert "margin_bridge" not in analyst.bindings[0]
    assert {"get_schema", "run_sql", "forecast_demand", "check_data_quality"} <= set(analyst.bindings[0])


def test_postgres_checkpointer_resumes_a_thread(agent, db):
    with PostgresSaver.from_conn_string(get_settings().database_url) as checkpointer:
        checkpointer.setup()
        ask, _ = agent(
            [route("analysis"), route("analysis")],
            [AIMessage("Saved."), AIMessage("Resumed.")],
            checkpointer=checkpointer,
        )
        ask("Remember this")
        state = ask("Still there?")
    assert [m.text for m in state["messages"]] == ["Remember this", "Saved.", "Still there?", "Resumed."]
