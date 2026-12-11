"""Graph behaviour with scripted models: routing, tools, forecasts, validation, budgets, memory and
human-in-the-loop pauses."""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from marginpilot import reports
from marginpilot.agent import graph as agent_graph
from marginpilot.agent.graph import NOT_APPROVER, OUT_OF_SCOPE, REJECTED, Models, Route, build_graph
from marginpilot.config import Settings, get_settings
from marginpilot.tools.memory_tool import load_preferences

GT1_BRIDGE = {"base_period": "2024Q3", "current_period": "2025Q3", "region": "EU-W", "segment": "Passenger"}
USER = "u1"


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


GT1_ANSWER = [call("margin_bridge", GT1_BRIDGE), cite("margin_bridge", "bridge", "item", "mix", "eur")]


@dataclass
class Session:
    graph: Any
    config: dict
    role: str
    analyst: ScriptedModel

    def ask(self, question: str) -> dict:
        inputs = {"messages": [HumanMessage(question)], "role": self.role, "user_id": USER}
        return self.graph.invoke(inputs, self.config)

    def resume(self, value) -> dict:
        return self.graph.invoke(Command(resume=value), self.config)

    @property
    def pending(self) -> dict | None:
        interrupts = self.graph.get_state(self.config).interrupts
        return interrupts[0].value if interrupts else None


@pytest.fixture
def outbox(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reports, "get_settings", lambda: Settings(_env_file=None, report_outbox=str(tmp_path))
    )
    return tmp_path


@pytest.fixture
def agent(memory_warehouse, outbox):
    def start(router_replies, analyst_replies, role="analyst", checkpointer=None, store=None) -> Session:
        router = ScriptedModel(replies=router_replies)
        analyst = ScriptedModel(replies=analyst_replies)
        models = Models(analyst=analyst.bind_tools, router=lambda: router.with_structured_output(Route))
        graph = build_graph(models).compile(
            checkpointer=checkpointer or InMemorySaver(),
            store=store if store is not None else InMemoryStore(),
        )
        config = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 30}
        return Session(graph, config, role, analyst)

    return start


# Routing, tools and validation


def test_tool_loop_ends_with_a_grounded_answer(agent):
    s = agent([route("analysis")], list(GT1_ANSWER))
    state = s.ask("Why did EU-W Passenger margin fall?")

    assert [r["tool"] for r in state["results"]] == ["margin_bridge"]
    assert state["messages"][-1].text.startswith("mix: -")
    assert state["grounding"]["ok"]
    assert state["replans"] == 0


def test_unsupported_number_triggers_one_replan(agent):
    s = agent([route("analysis")], [GT1_ANSWER[0], AIMessage("Margin fell 987,654.32 EUR."), GT1_ANSWER[1]])
    state = s.ask("Why did margin fall?")

    assert state["replans"] == 1
    assert state["grounding"]["ok"]
    feedback = [m for m in state["messages"] if isinstance(m, HumanMessage) and m.name == "validator"]
    assert "987,654.32" in feedback[0].text


def test_answer_is_flagged_after_the_replan_budget(agent):
    s = agent([route("analysis")], [AIMessage("Margin fell 987,654.32 EUR.") for _ in range(3)])
    state = s.ask("Why did margin fall?")

    assert not state["grounding"]["ok"]
    assert "could not be traced to a tool result: 987,654.32" in state["messages"][-1].text
    assert sum(isinstance(m, AIMessage) for m in state["messages"]) == 3


def test_out_of_scope_is_refused_without_the_analyst(agent):
    s = agent([route("out_of_scope")], [])
    state = s.ask("Write me a poem about tyres")
    assert state["messages"][-1].text == OUT_OF_SCOPE
    assert s.analyst.seen == []


def test_forecast_is_dispatched_by_the_router(agent):
    s = agent(
        [route("forecast", regions=["EU-W"], segments=["Passenger"], horizon_weeks=4)],
        [cite("forecast_demand", "forecast summary", "series", "EU-W|Passenger", "forecast_units")],
    )
    state = s.ask("Forecast Passenger demand in EU-W for 4 weeks")

    assert [r["tool"] for r in state["results"]] == ["forecast_demand"]
    assert len(s.analyst.seen) == 1  # the forecast ran before the analyst's first call
    assert state["grounding"]["ok"]


def test_tool_budget_forces_an_answer_without_tools(agent, monkeypatch):
    monkeypatch.setattr(agent_graph, "get_settings", lambda: Settings(_env_file=None, max_tool_calls=1))
    s = agent([route("analysis")], [call("check_data_quality", {}), AIMessage("Data issues were found.")])
    s.ask("Is the data OK?")
    assert s.analyst.bindings[-1] == []
    assert "budget" in s.analyst.seen[-1][0].text


def test_viewer_is_not_offered_cost_tools(agent):
    s = agent([route("analysis")], [AIMessage("I can only show aggregated sales.")], role="viewer")
    s.ask("Show unit cost by SKU")
    assert "margin_bridge" not in s.analyst.bindings[0]
    assert {"get_schema", "run_sql", "forecast_demand", "check_data_quality"} <= set(s.analyst.bindings[0])


# Memory


def test_conversation_persists_across_turns(agent):
    s = agent(
        [route("analysis"), route("analysis")], [AIMessage("First answer."), AIMessage("Second answer.")]
    )
    s.ask("First question")
    state = s.ask("Second question")

    assert [m.text for m in state["messages"]] == [
        "First question",
        "First answer.",
        "Second question",
        "Second answer.",
    ]
    assert len(s.analyst.seen[1]) == 4  # system prompt + the three earlier messages


def test_preferences_are_saved_and_used_for_forecasts(agent):
    store = InMemoryStore()
    prefs = {"regions": ["UK"], "segments": ["Passenger"], "horizon_weeks": 4}
    s = agent(
        [route("analysis"), route("forecast")],
        [
            call("save_preferences", prefs),
            AIMessage("Saved your defaults."),
            cite("forecast_demand", "forecast summary", "series", "UK|Passenger", "forecast_units"),
        ],
        store=store,
    )
    s.ask("From now on use UK Passenger and a 4-week horizon")
    state = s.ask("Forecast demand")

    assert load_preferences(store, USER) == prefs
    dispatched = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage) and m.tool_calls)
    assert dispatched.tool_calls[0]["args"] == {
        "regions": ["UK"],
        "segments": ["Passenger"],
        "horizon_weeks": 4,
    }


def test_postgres_checkpointer_resumes_a_thread(agent, db):
    with PostgresSaver.from_conn_string(get_settings().database_url) as checkpointer:
        checkpointer.setup()
        s = agent(
            [route("analysis"), route("analysis")],
            [AIMessage("Saved."), AIMessage("Resumed.")],
            checkpointer=checkpointer,
        )
        s.ask("Remember this")
        state = s.ask("Still there?")
    assert [m.text for m in state["messages"]] == ["Remember this", "Saved.", "Still there?", "Resumed."]


# Human in the loop


def test_clarification_pauses_then_continues(agent):
    s = agent([route("analysis", clarification="Which two periods?"), route("analysis")], list(GT1_ANSWER))
    s.ask("Compare EU-W Passenger margin")
    assert s.pending == {"type": "clarify", "question": "Which two periods?"}

    state = s.resume("2024Q3 vs 2025Q3")
    texts = [m.text for m in state["messages"]]
    assert texts[1:3] == ["Which two periods?", "2024Q3 vs 2025Q3"]
    assert state["grounding"]["ok"]
    assert s.pending is None


def test_only_one_clarification_per_question(agent):
    s = agent(
        [route("analysis", clarification="A?"), route("analysis", clarification="B?")], [AIMessage("Answer.")]
    )
    s.ask("Something vague")
    state = s.resume("more detail")
    assert s.pending is None
    assert state["messages"][-1].text == "Answer."


def test_report_is_published_after_approval(agent, outbox):
    s = agent([route("report")], list(GT1_ANSWER))
    s.ask("Prepare a margin report for the regional head")
    assert s.pending["type"] == "approve_report"
    assert s.pending["grounded"]

    state = s.resume({"action": "approve", "role": "approver"})
    assert state["messages"][-1].text.startswith("Report published:")
    [report] = outbox.glob("report-*.html")
    html = report.read_text(encoding="utf-8")
    assert state["results"][0]["id"] in html
    assert "<table" in html


def test_only_an_approver_can_publish(agent, outbox):
    s = agent([route("report")], list(GT1_ANSWER))
    s.ask("Prepare a margin report")
    state = s.resume({"action": "approve", "role": "analyst"})
    assert state["messages"][-1].text == NOT_APPROVER
    assert list(outbox.glob("*.html")) == []


def test_report_can_be_revised_then_rejected(agent, outbox):
    s = agent([route("report")], [*GT1_ANSWER, GT1_ANSWER[1]])
    s.ask("Prepare a margin report")
    s.resume({"action": "revise", "comment": "Make it shorter"})
    assert s.pending["type"] == "approve_report"

    state = s.resume({"action": "reject"})
    assert "Revise the report: Make it shorter" in [m.text for m in state["messages"]]
    assert state["messages"][-1].text == REJECTED
    assert list(outbox.glob("*.html")) == []
