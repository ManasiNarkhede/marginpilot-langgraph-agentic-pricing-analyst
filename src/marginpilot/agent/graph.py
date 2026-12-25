"""Agent graph.

    START -> start_turn -> router -> refuse -----------------------------> END
                                  -> clarify (interrupt) -> router
                                  -> forecast (dispatches forecast_demand) -> tools
                                  -> analyst <-> tools -> collect -> analyst
    analyst (answer) -> validate -> END
                                 -> analyst (feedback, at most max_replans times)
                                 -> approval (interrupt, reports only) -> publish -> END
                                                                       -> analyst (revise) | END (reject)

Nodes that return Command objects declare their destinations in their type hints.
"""

import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, field_validator

from marginpilot import reports
from marginpilot.agent.events import VALIDATOR
from marginpilot.agent.state import AgentState
from marginpilot.config import get_settings
from marginpilot.guards.grounding import check_grounding
from marginpilot.llm import analyst_model, router_model
from marginpilot.tools import ALL_TOOLS, forecast_demand, tools_for_role
from marginpilot.tools.memory_tool import load_preferences
from marginpilot.warehouse import Region, Segment

PROMPTS = Path(__file__).parent / "prompts"
ANALYST_PROMPT = (PROMPTS / "analyst.md").read_text(encoding="utf-8")
ROUTER_PROMPT = (PROMPTS / "router.md").read_text(encoding="utf-8")
BUDGET_NOTE = (
    "\n\nThe tool budget for this question is used up. Answer now with the results you already have."
)
OUT_OF_SCOPE = (
    "I can only help with this company's sales, prices, margin, demand forecasts, data quality "
    "and pricing policies. "
    "Try asking, for example, why margin changed in a region or what demand to expect next quarter."
)
NOT_APPROVER = "Only an approver can publish reports, so the report was not published."
REJECTED = "The report was not published."
ROUTER_CONTEXT = 6
MAX_CLARIFICATIONS = 1
DEFAULT_HORIZON = 12


class Route(BaseModel):
    """Route the latest user message."""

    intent: Literal["analysis", "forecast", "report", "out_of_scope"]
    regions: list[Region] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    horizon_weeks: int | None = Field(None, ge=1, le=26)
    clarification: str | None = Field(
        None,
        description="A short question to ask only when essential details are missing and have no default",
    )

    @field_validator("horizon_weeks", "clarification", mode="before")
    @classmethod
    def _none_as_text(cls, value):
        """Some models write an empty field as the text "None" or "null"."""
        return None if _empty(value) else value

    @field_validator("regions", "segments", mode="before")
    @classmethod
    def _empty_list(cls, value):
        return [] if _empty(value) else value


def _empty(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})


def default_router() -> Runnable:
    return router_model().with_structured_output(Route, method="function_calling")


@dataclass(frozen=True)
class Models:
    """Model factories, injectable so tests can use scripted models."""

    analyst: Callable[[Sequence[BaseTool]], Runnable] = analyst_model
    router: Callable[[], Runnable] = default_router


def build_graph(models: Models | None = None) -> StateGraph:
    models = models or Models()
    settings = get_settings()

    def router(state: AgentState) -> Command[Literal["refuse", "clarify", "forecast", "analyst"]]:
        prefs = state.get("prefs") or {}
        prompt = ROUTER_PROMPT + (f"\n\nThe user's saved defaults: {json.dumps(prefs)}" if prefs else "")
        route: Route = models.router().invoke([SystemMessage(prompt), *_conversation(state["messages"])])
        if route.intent == "forecast":
            route.regions = route.regions or prefs.get("regions", [])
            route.segments = route.segments or prefs.get("segments", [])
            route.horizon_weeks = route.horizon_weeks or prefs.get("horizon_weeks") or DEFAULT_HORIZON

        if route.intent == "out_of_scope":
            goto = "refuse"
        elif route.clarification and state.get("clarifications", 0) < MAX_CLARIFICATIONS:
            goto = "clarify"
        else:
            goto = "forecast" if route.intent == "forecast" else "analyst"
        return Command(goto=goto, update={"route": route.model_dump()})

    def analyst(state: AgentState) -> dict:
        within_budget = (
            state.get("tool_calls", 0) < settings.max_tool_calls
            and state.get("turn_tokens", 0) < settings.max_turn_tokens
        )
        tools = tools_for_role(state.get("role", "viewer")) if within_budget else []
        prompt = ANALYST_PROMPT if within_budget else ANALYST_PROMPT + BUDGET_NOTE
        reply = models.analyst(tools).invoke([SystemMessage(prompt), *state["messages"]])
        used = (reply.usage_metadata or {}).get("total_tokens", 0)
        return {"messages": [reply], "turn_tokens": state.get("turn_tokens", 0) + used}

    def validate(state: AgentState) -> Command[Literal["analyst", "approval", "__end__"]]:
        answer = state["messages"][-1]
        verdict = check_grounding(answer.text, state.get("results", []), _user_text(state["messages"]))
        update = {"grounding": asdict(verdict)}
        done = "approval" if state["route"]["intent"] == "report" else END
        if verdict.ok:
            return Command(goto=done, update=update)
        if state.get("replans", 0) < settings.max_replans:
            feedback = HumanMessage(_feedback(verdict.unsupported, verdict.unknown_citations), name=VALIDATOR)
            return Command(
                goto="analyst",
                update={**update, "replans": state.get("replans", 0) + 1, "messages": [feedback]},
            )
        warning = "\n\nNote: these figures could not be traced to a tool result: " + ", ".join(
            verdict.unsupported + verdict.unknown_citations
        )
        return Command(
            goto=done, update={**update, "messages": [AIMessage(answer.text + warning, id=answer.id)]}
        )

    graph = StateGraph(AgentState)
    graph.add_node("start_turn", start_turn)
    graph.add_node("router", router)
    graph.add_node("clarify", clarify)
    graph.add_node("refuse", refuse)
    graph.add_node("forecast", dispatch_forecast)
    graph.add_node("analyst", analyst)
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    graph.add_node("collect", collect)
    graph.add_node("validate", validate)
    graph.add_node("approval", approval)
    graph.add_node("publish", publish)
    graph.add_edge(START, "start_turn")
    graph.add_edge("start_turn", "router")
    graph.add_edge("clarify", "router")
    graph.add_edge("refuse", END)
    graph.add_edge("forecast", "tools")
    graph.add_conditional_edges("analyst", tools_condition, {"tools": "tools", END: "validate"})
    graph.add_edge("tools", "collect")
    graph.add_edge("collect", "analyst")
    graph.add_edge("publish", END)
    return graph


def start_turn(state: AgentState, runtime: Runtime) -> dict:
    """Reset per-turn counters and load the user's saved defaults."""
    prefs = load_preferences(runtime.store, state.get("user_id", "local")) if runtime.store else {}
    return {
        "prefs": prefs,
        "grounding": {},
        "tool_calls": 0,
        "turn_tokens": 0,
        "replans": 0,
        "clarifications": 0,
    }


def clarify(state: AgentState) -> dict:
    """Pause and ask for missing details. Nothing runs before interrupt(): the node restarts on resume."""
    question = state["route"]["clarification"]
    answer = interrupt({"type": "clarify", "question": question})
    return {
        "messages": [AIMessage(question), HumanMessage(str(answer))],
        "clarifications": state.get("clarifications", 0) + 1,
    }


def refuse(state: AgentState) -> dict:
    return {"messages": [AIMessage(OUT_OF_SCOPE)]}


def dispatch_forecast(state: AgentState) -> dict:
    """Call forecast_demand directly with the router's scope, saving a model round trip."""
    route = state["route"]
    args = {
        "regions": route["regions"] or None,
        "segments": route["segments"] or None,
        "horizon_weeks": route["horizon_weeks"],
    }
    call = {
        "name": forecast_demand.name,
        "args": args,
        "id": f"route-{uuid.uuid4().hex[:8]}",
        "type": "tool_call",
    }
    return {"messages": [AIMessage("", tool_calls=[call])]}


def collect(state: AgentState) -> dict:
    """Move the artifacts of the latest tool messages into state so answers can be checked against them."""
    tool_messages = []
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            break
        tool_messages.append(message)
    artifacts = [m.artifact for m in reversed(tool_messages) if m.artifact]
    return {"results": artifacts, "tool_calls": state.get("tool_calls", 0) + len(tool_messages)}


def approval(state: AgentState) -> Command[Literal["publish", "analyst", "__end__"]]:
    """Pause until a person approves, revises or rejects the report. Only the approver role may publish."""
    decision = interrupt(
        {
            "type": "approve_report",
            "preview": state["messages"][-1].text,
            "grounded": state["grounding"]["ok"],
        }
    )
    action = decision.get("action")
    if action == "approve" and decision.get("role") == "approver":
        return Command(goto="publish")
    # The outcome messages carry no figures, so the report's grounding verdict no longer applies.
    if action == "approve":
        return Command(goto=END, update={"messages": [AIMessage(NOT_APPROVER)], "grounding": {}})
    if action == "revise":
        comment = HumanMessage(f"Revise the report: {decision.get('comment', '')}")
        return Command(goto="analyst", update={"messages": [comment]})
    return Command(goto=END, update={"messages": [AIMessage(REJECTED)], "grounding": {}})


def publish(state: AgentState, config: RunnableConfig) -> dict:
    report = state["messages"][-1].text
    published = reports.publish(report, state.get("results", []), config["configurable"]["thread_id"])
    return {"messages": [AIMessage(f"Report published: {published.report_id}")], "grounding": {}}


def _conversation(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Recent user questions and final answers, without tool traffic or validator notes."""
    plain = [
        m
        for m in messages
        if (isinstance(m, HumanMessage) and m.name != VALIDATOR)
        or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
    return plain[-ROUTER_CONTEXT:]


def _user_text(messages: list[AnyMessage]) -> str:
    """Everything the user typed in this conversation; numbers in it may be repeated freely."""
    return "\n".join(m.text for m in messages if isinstance(m, HumanMessage) and m.name != VALIDATOR)


def _feedback(unsupported: list[str], unknown_citations: list[str]) -> str:
    problems = []
    if unsupported:
        problems.append(f"these figures are not in any tool result: {', '.join(unsupported)}")
    if unknown_citations:
        problems.append(f"these result ids do not exist: {', '.join(unknown_citations)}")
    return (
        f"Validator: {'; '.join(problems)}. Rewrite the answer using numbers exactly as the tools "
        "returned them (rounding is fine) and cite their result ids. Call a tool if a number is missing; "
        "never compute one."
    )
