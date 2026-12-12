"""Plain events describing a turn, shared by the CLI and the HTTP API.

Progress: route, tool_call, tool_result, validator. Final: answer, or interrupt when the graph is paused.
"""

from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import StateSnapshot

VALIDATOR = "validator"


def progress_events(update: dict) -> Iterator[dict]:
    """Events for one `stream_mode="updates"` chunk."""
    for node, output in update.items():
        if not isinstance(output, dict):
            continue
        if node == "router":
            yield {"type": "route", "intent": output["route"]["intent"]}
        elif node in ("analyst", "forecast"):
            for call in output["messages"][-1].tool_calls:
                yield {"type": "tool_call", "name": call["name"], "args": call["args"]}
        elif node == "collect":
            for result in output["results"]:
                yield {"type": "tool_result", "id": result["id"], "tool": result["tool"]}
        elif node == "validate" and not output["grounding"]["ok"]:
            yield {"type": "validator", **output["grounding"]}


def final_event(snapshot: StateSnapshot) -> dict:
    """The answer, or the pending request when the graph is paused, with the results the text cites."""
    values = snapshot.values
    if snapshot.interrupts:
        request = snapshot.interrupts[0].value
        return {
            "type": "interrupt",
            "request": request,
            "results": _cited(request.get("preview", ""), values),
        }
    text = values["messages"][-1].text
    return {
        "type": "answer",
        "text": text,
        "grounding": values.get("grounding") or None,
        "results": _cited(text, values),
    }


def _cited(text: str, values: dict) -> list[dict]:
    return [
        {key: r[key] for key in ("id", "tool", "args", "rows")}
        for r in values.get("results", [])
        if f"[{r['id']}]" in text
    ]


def transcript(snapshot: StateSnapshot) -> list[dict]:
    """User questions and assistant replies, without tool traffic or validator notes."""
    return [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "text": m.text}
        for m in snapshot.values.get("messages", [])
        if (isinstance(m, HumanMessage) and m.name != VALIDATOR)
        or (isinstance(m, AIMessage) and not m.tool_calls)
    ]
