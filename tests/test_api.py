"""HTTP API with a scripted graph: authentication, streamed turns, approvals and thread privacy."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from scripted import gt1_answer, route, scripted_graph

from marginpilot.api.app import create_app
from marginpilot.config import ApiUser

ANALYST, OTHER, APPROVER = "key-anna", "key-ben", "key-carla"
KEYS = {
    ANALYST: ApiUser(user="anna", role="analyst"),
    OTHER: ApiUser(user="ben", role="analyst"),
    APPROVER: ApiUser(user="carla", role="approver"),
}


@pytest.fixture
def api(memory_warehouse, outbox):
    clients = []

    def start(router_replies: list, analyst_replies: list, local_sign_in: bool = False) -> TestClient:
        graph, _ = scripted_graph(router_replies, analyst_replies)
        client = TestClient(create_app(graph=graph, api_keys=KEYS, local_sign_in=local_sign_in))
        clients.append(client.__enter__())
        return client

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def events(response) -> list[dict]:
    assert response.status_code == 200, response.text
    return [json.loads(block.split("data: ", 1)[1]) for block in response.text.strip().split("\n\n")]


def chat(client: TestClient, key: str, message: str, thread_id: str | None = None):
    return client.post("/chat", json={"message": message, "thread_id": thread_id}, headers={"X-API-Key": key})


def resume(client: TestClient, key: str, thread_id: str, value):
    return client.post(f"/threads/{thread_id}/resume", json={"value": value}, headers={"X-API-Key": key})


def test_requests_need_a_valid_key(api):
    client = api([], [])
    assert client.get("/health").status_code == 200
    assert client.get("/me").status_code == 401
    assert client.get("/me", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/me", headers={"X-API-Key": ANALYST}).json() == {"user": "anna", "role": "analyst"}


def test_local_sign_in_is_off_by_default(api):
    client = api([], [])
    assert client.get("/local-users").status_code == 404
    assert client.get("/me", headers={"X-Local-User": "anna"}).status_code == 401


def test_local_sign_in_names_a_configured_user(api):
    client = api([route("report")], gt1_answer(), local_sign_in=True)
    assert client.get("/local-users").json() == [
        {"user": "anna", "role": "analyst"},
        {"user": "ben", "role": "analyst"},
        {"user": "carla", "role": "approver"},
    ]
    assert client.get("/me", headers={"X-Local-User": "carla"}).json() == {
        "user": "carla",
        "role": "approver",
    }
    assert client.get("/me", headers={"X-Local-User": "mallory"}).status_code == 401

    # Roles still apply: the analyst cannot approve, the approver can.
    analyst, approver = {"X-Local-User": "anna"}, {"X-Local-User": "carla"}
    started = client.post("/chat", json={"message": "Prepare a margin report"}, headers=analyst)
    thread_id = events(started)[0]["thread_id"]
    approve = {"value": {"action": "approve"}}
    assert client.post(f"/threads/{thread_id}/resume", json=approve, headers=analyst).status_code == 403
    published = client.post(f"/threads/{thread_id}/resume", json=approve, headers=approver)
    assert events(published)[-1]["text"].startswith("Report published:")


def test_chat_streams_progress_and_a_grounded_answer(api):
    client = api([route("analysis")], gt1_answer())
    stream = events(chat(client, ANALYST, "Why did EU-W Passenger margin fall?"))

    assert [e["type"] for e in stream] == ["thread", "route", "tool_call", "tool_result", "answer"]
    answer = stream[-1]
    assert answer["grounding"]["ok"]
    assert [r["tool"] for r in answer["results"]] == ["margin_bridge"]
    assert "bridge" in answer["results"][0]["rows"]


def test_report_approval_needs_an_approver_key(api):
    client = api([route("report")], gt1_answer())
    stream = events(chat(client, ANALYST, "Prepare a margin report"))
    thread_id = stream[0]["thread_id"]
    assert stream[-1]["type"] == "interrupt"
    assert stream[-1]["request"]["type"] == "approve_report"
    assert [r["tool"] for r in stream[-1]["results"]] == ["margin_bridge"]  # the draft's sources, for review

    forged = resume(client, ANALYST, thread_id, {"action": "approve", "role": "approver"})
    assert forged.status_code == 403
    assert resume(client, APPROVER, thread_id, {"action": "maybe"}).status_code == 422

    published = events(resume(client, APPROVER, thread_id, {"action": "approve"}))
    assert published[-1]["text"].startswith("Report published:")
    assert published[-1]["grounding"] is None  # no figures in the outcome, so no stale verdict


def test_threads_are_private_to_their_owner(api):
    client = api([route("analysis")], [AIMessage("Hello.")])
    thread_id = events(chat(client, ANALYST, "Hi"))[0]["thread_id"]

    own = client.get(f"/threads/{thread_id}", headers={"X-API-Key": ANALYST}).json()
    assert own["messages"] == [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello."}]
    assert own["pending"] is None
    assert client.get(f"/threads/{thread_id}", headers={"X-API-Key": OTHER}).status_code == 403
    assert chat(client, OTHER, "Me too", thread_id).status_code == 403
    assert client.get(f"/threads/{thread_id}", headers={"X-API-Key": APPROVER}).status_code == 200
    assert client.get("/threads/unknown", headers={"X-API-Key": ANALYST}).status_code == 404


def test_paused_threads_must_be_resumed_first(api):
    client = api([route("analysis", clarification="Which periods?")], [])
    thread_id = events(chat(client, ANALYST, "Compare margin"))[0]["thread_id"]

    assert chat(client, ANALYST, "Another question", thread_id).status_code == 409
    pending = client.get(f"/threads/{thread_id}", headers={"X-API-Key": ANALYST}).json()["pending"]
    assert pending == {"type": "clarify", "question": "Which periods?"}


def test_failures_become_an_error_event(api):
    client = api([route("analysis")], [])  # the analyst has no reply, so the model call fails
    stream = events(chat(client, ANALYST, "Anything"))
    assert stream[-1] == {"type": "error", "message": "The request failed. Please try again."}
