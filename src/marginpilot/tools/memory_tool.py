"""Long-term memory: the user's default regions, segments and forecast horizon, kept across conversations."""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.store.base import BaseStore

from marginpilot.warehouse import Region, Segment

PREFS_KEY = "defaults"


def namespace(user_id: str) -> tuple[str, ...]:
    return ("prefs", user_id)


def load_preferences(store: BaseStore, user_id: str) -> dict:
    item = store.get(namespace(user_id), PREFS_KEY)
    return dict(item.value) if item else {}


@tool
def save_preferences(
    state: Annotated[dict, InjectedState],
    store: Annotated[BaseStore, InjectedStore()],
    regions: list[Region] | None = None,
    segments: list[Segment] | None = None,
    horizon_weeks: int | None = None,
) -> str:
    """Remember the user's default regions, segments or forecast horizon (1-26 weeks) for future
    conversations. Call only when the user asks you to remember or change a default."""
    user_id = state.get("user_id", "local")
    changes = {"regions": regions, "segments": segments, "horizon_weeks": horizon_weeks}
    if horizon_weeks is not None and not 1 <= horizon_weeks <= 26:
        raise ValueError("horizon_weeks must be between 1 and 26.")
    saved = load_preferences(store, user_id) | {k: v for k, v in changes.items() if v is not None}
    store.put(namespace(user_id), PREFS_KEY, saved)
    return f"Saved defaults: {saved}"
