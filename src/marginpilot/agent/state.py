import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Role = Literal["viewer", "analyst", "approver"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation, checkpointed per thread
    role: Role
    results: Annotated[list[dict], operator.add]  # tool artifacts, citable by id
