"""HTTP API for the agent. Each turn is streamed as server-sent events (see agent/events.py).

Run: uv run --env-file .env uvicorn marginpilot.api.app:app --port 8000
"""

import json
import logging
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command, StateSnapshot
from pydantic import BaseModel, Field

from marginpilot.agent.events import final_event, progress_events, transcript
from marginpilot.agent.graph import build_graph
from marginpilot.api.auth import make_authenticator
from marginpilot.config import ApiUser, get_settings

log = logging.getLogger("marginpilot.api")
RECURSION_LIMIT = 40
DECISIONS = {"approve", "revise", "reject"}


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(None, max_length=64)


class ResumeRequest(BaseModel):
    value: Any  # clarification: the answer text; report approval: {"action": ..., "comment": ...}


def create_app(
    graph=None, api_keys: Mapping[str, ApiUser] | None = None, local_sign_in: bool | None = None
) -> FastAPI:
    """graph: a compiled graph to serve (tests). By default a Postgres-backed graph is opened at startup.
    api_keys and local_sign_in override the settings (tests)."""
    settings = get_settings()
    keys = api_keys if api_keys is not None else settings.api_keys
    local = settings.local_sign_in if local_sign_in is None else local_sign_in

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if graph is not None:
            app.state.graph = graph
            yield
            return
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        url = settings.database_url
        with (
            PostgresSaver.from_conn_string(url) as checkpointer,
            PostgresStore.from_conn_string(url) as store,
        ):
            checkpointer.setup()
            store.setup()
            app.state.graph = build_graph().compile(checkpointer=checkpointer, store=store)
            yield

    app = FastAPI(title="MarginPilot API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )
    User = Annotated[ApiUser, Depends(make_authenticator(keys, local_sign_in=local))]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/local-users")
    def local_users() -> list[ApiUser]:
        """Users the app may sign in as without a key (names and roles only). 404 unless LOCAL_SIGN_IN."""
        if not local:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Local sign-in is off.")
        return list({user.user: user for user in keys.values()}.values())

    @app.get("/me")
    def me(user: User) -> ApiUser:
        return user

    @app.post("/chat")
    def chat(body: ChatRequest, request: Request, user: User) -> StreamingResponse:
        graph = request.app.state.graph
        thread_id = body.thread_id or uuid.uuid4().hex
        snapshot = graph.get_state(_config(thread_id))
        if snapshot.values:
            _check_access(snapshot, user)
        if snapshot.interrupts:
            raise HTTPException(status.HTTP_409_CONFLICT, "This conversation is waiting for a decision.")
        inputs = {"messages": [HumanMessage(body.message)], "role": user.role, "user_id": user.user}
        return _stream(graph, inputs, thread_id, user)

    @app.post("/threads/{thread_id}/resume")
    def resume(thread_id: str, body: ResumeRequest, request: Request, user: User) -> StreamingResponse:
        graph = request.app.state.graph
        snapshot = _existing(graph, thread_id, user)
        if not snapshot.interrupts:
            raise HTTPException(status.HTTP_409_CONFLICT, "This conversation is not waiting for a decision.")
        value = body.value
        if snapshot.interrupts[0].value["type"] == "approve_report":
            if not isinstance(value, dict) or value.get("action") not in DECISIONS:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT, f"action must be one of {sorted(DECISIONS)}."
                )
            if value["action"] == "approve" and user.role != "approver":
                raise HTTPException(status.HTTP_403_FORBIDDEN, "Only an approver can approve reports.")
            value = {**value, "role": user.role}
        return _stream(graph, Command(resume=value), thread_id, user)

    @app.get("/threads/{thread_id}")
    def thread(thread_id: str, request: Request, user: User) -> dict:
        snapshot = _existing(request.app.state.graph, thread_id, user)
        pending = final_event(snapshot)["request"] if snapshot.interrupts else None
        return {"thread_id": thread_id, "messages": transcript(snapshot), "pending": pending}

    return app


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def _existing(graph, thread_id: str, user: ApiUser) -> StateSnapshot:
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.values:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")
    _check_access(snapshot, user)
    return snapshot


def _check_access(snapshot: StateSnapshot, user: ApiUser) -> None:
    """Conversations are private to their owner; approvers may open any conversation to review reports."""
    if snapshot.values.get("user_id") != user.user and user.role != "approver":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This conversation belongs to another user.")


def _stream(graph, payload, thread_id: str, user: ApiUser) -> StreamingResponse:
    def events() -> Iterator[str]:
        config, started = _config(thread_id), time.perf_counter()
        yield _sse({"type": "thread", "thread_id": thread_id})
        try:
            for update in graph.stream(payload, config, stream_mode="updates"):
                for event in progress_events(update):
                    yield _sse(event)
            yield _sse(final_event(graph.get_state(config)))
        except Exception:
            log.exception("Turn failed: thread=%s user=%s", thread_id, user.user)
            yield _sse({"type": "error", "message": "The request failed. Please try again."})
        finally:
            log.info(
                "Turn: thread=%s user=%s role=%s %.2fs",
                thread_id,
                user.user,
                user.role,
                time.perf_counter() - started,
            )

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


def _sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


app = create_app()
