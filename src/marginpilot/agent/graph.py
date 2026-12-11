"""Agent graph.

    START -> router -> refuse ----------------------------------> END
                    -> forecast (dispatches forecast_demand) -> tools
                    -> analyst <-> tools -> collect -> analyst
    analyst (answer) -> validate -> END, or back to analyst with feedback (at most max_replans times)

The router and validator return Command objects, so their destinations are declared in their type hints.
"""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from pydantic import BaseModel, Field

from marginpilot.agent.state import AgentState
from marginpilot.config import get_settings
from marginpilot.guards.grounding import check_grounding
from marginpilot.llm import analyst_model, router_model
from marginpilot.tools import ALL_TOOLS, forecast_demand, tools_for_role

PROMPTS = Path(__file__).parent / "prompts"
ANALYST_PROMPT = (PROMPTS / "analyst.md").read_text(encoding="utf-8")
ROUTER_PROMPT = (PROMPTS / "router.md").read_text(encoding="utf-8")
BUDGET_NOTE = (
    "\n\nThe tool budget for this question is used up. Answer now with the results you already have."
)
OUT_OF_SCOPE = (
    "I can only help with this company's sales, prices, margin, demand forecasts and data quality. "
    "Try asking, for example, why margin changed in a region or what demand to expect next quarter."
)
VALIDATOR = "validator"
ROUTER_CONTEXT = 6

Region = Literal["EU-W", "EU-N", "UK", "NA", "IN", "BR"]
Segment = Literal["Passenger", "SUV/4x4", "Light Truck", "Truck & Bus", "Two-Wheeler"]


class Route(BaseModel):
    """Route the latest user message."""

    intent: Literal["analysis", "forecast", "out_of_scope"]
    regions: list[Region] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    horizon_weeks: int = Field(12, ge=1, le=26)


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

    def router(state: AgentState) -> Command[Literal["refuse", "forecast", "analyst"]]:
        route: Route = models.router().invoke(
            [SystemMessage(ROUTER_PROMPT), *_conversation(state["messages"])]
        )
        goto = {"out_of_scope": "refuse", "forecast": "forecast", "analysis": "analyst"}[route.intent]
        return Command(
            goto=goto, update={"route": route.model_dump(), "tool_calls": 0, "turn_tokens": 0, "replans": 0}
        )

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

    def validate(state: AgentState) -> Command[Literal["analyst", "__end__"]]:
        answer = state["messages"][-1]
        verdict = check_grounding(answer.text, state.get("results", []), _question(state["messages"]))
        update = {"grounding": asdict(verdict)}
        if verdict.ok:
            return Command(goto=END, update=update)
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
            goto=END, update={**update, "messages": [AIMessage(answer.text + warning, id=answer.id)]}
        )

    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("refuse", refuse)
    graph.add_node("forecast", dispatch_forecast)
    graph.add_node("analyst", analyst)
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    graph.add_node("collect", collect)
    graph.add_node("validate", validate)
    graph.add_edge(START, "router")
    graph.add_edge("refuse", END)
    graph.add_edge("forecast", "tools")
    graph.add_conditional_edges("analyst", tools_condition, {"tools": "tools", END: "validate"})
    graph.add_edge("tools", "collect")
    graph.add_edge("collect", "analyst")
    return graph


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


def _conversation(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Recent user questions and final answers, without tool traffic or validator notes."""
    plain = [
        m
        for m in messages
        if (isinstance(m, HumanMessage) and m.name != VALIDATOR)
        or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
    return plain[-ROUTER_CONTEXT:]


def _question(messages: list[AnyMessage]) -> str:
    return next(m.text for m in reversed(messages) if isinstance(m, HumanMessage) and m.name != VALIDATOR)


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
