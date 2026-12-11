import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Role = Literal["viewer", "analyst", "approver"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation, checkpointed per thread
    user_id: str
    role: Role
    prefs: dict  # the user's saved defaults, loaded at the start of each turn
    results: Annotated[list[dict], operator.add]  # tool artifacts, citable by id
    route: dict  # router decision for the current turn
    grounding: dict  # validator verdict on the latest answer
    # Per-turn counters, reset by start_turn
    tool_calls: int
    turn_tokens: int
    replans: int
    clarifications: int
