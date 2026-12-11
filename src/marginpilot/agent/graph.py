"""Agent graph: the analyst model calls tools until it can answer.

START -> analyst -> tools -> collect -> analyst -> ... -> END
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from marginpilot.agent.state import AgentState
from marginpilot.llm import analyst_model
from marginpilot.tools import ALL_TOOLS, tools_for_role

ANALYST_PROMPT = (Path(__file__).parent / "prompts" / "analyst.md").read_text(encoding="utf-8")
ModelFactory = Callable[[Sequence[BaseTool]], Runnable]


def build_graph(model_factory: ModelFactory = analyst_model) -> StateGraph:
    def analyst(state: AgentState) -> dict:
        model = model_factory(tools_for_role(state.get("role", "viewer")))
        reply = model.invoke([SystemMessage(ANALYST_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(AgentState)
    graph.add_node("analyst", analyst)
    graph.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=True))
    graph.add_node("collect", collect)
    graph.add_edge(START, "analyst")
    graph.add_conditional_edges("analyst", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "collect")
    graph.add_edge("collect", "analyst")
    return graph


def collect(state: AgentState) -> dict:
    """Move the artifacts of the latest tool messages into state so answers can be checked against them."""
    artifacts = []
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            break
        if message.artifact:
            artifacts.append(message.artifact)
    return {"results": artifacts[::-1]}
