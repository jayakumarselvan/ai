import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pymongo import MongoClient

from app.main import create_app

IAM = "https://iam.cloud.ibm.com/identity/token"
WX = "https://wx.example.test/wx"

ENV = {
    "WATSONX_API_KEY": "test-key",
    "WATSONX_URL": "https://ml.example.test",
    "WATSONX_WX_URL": WX,
    "WATSONX_PROJECT_ID": "project-1",
    "WATSONX_API_VERSION": "2025-02-06",
}


@pytest.fixture(autouse=True)
def require_mongo():
    client = MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except Exception:
        pytest.skip("Local MongoDB is not running")
    finally:
        client.close()


@pytest.fixture
def client(monkeypatch):
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    with respx.mock:
        respx.post(IAM).mock(return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600}))
        with TestClient(create_app()) as test_client:
            yield test_client


def mock_create():
    session = respx.post(f"{WX}/v1/prompt_sessions").mock(return_value=httpx.Response(201, json={"id": "sess-1"}))
    entry = respx.post(f"{WX}/v1/prompt_sessions/sess-1/entries").mock(return_value=httpx.Response(201, json={"id": "entry-1"}))
    return session, entry


def test_create_and_list_session(client):
    session, entry = mock_create()
    resp = client.post("/api/sessions", json={"title": "First chat", "model_id": "a/text"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["id"] == "sess-1" and body["title"] == "First chat" and body["mode"] == "chat"
    assert json.loads(session.calls[0].request.content) == {"name": "First chat"}
    assert session.calls[0].request.url.params["project_id"] == "project-1"
    sent_entry = json.loads(entry.calls[0].request.content)
    assert sent_entry["prompt"] == {"model_id": "a/text", "data": {}}
    listed = client.get("/api/sessions").json()
    assert [s["id"] for s in listed] == ["sess-1"]


def test_failed_entry_creation_cleans_up_the_watsonx_session(client):
    respx.post(f"{WX}/v1/prompt_sessions").mock(return_value=httpx.Response(201, json={"id": "sess-1"}))
    respx.post(f"{WX}/v1/prompt_sessions/sess-1/entries").mock(return_value=httpx.Response(400, text="secret detail"))
    cleanup = respx.delete(f"{WX}/v1/prompt_sessions/sess-1").mock(return_value=httpx.Response(204))
    resp = client.post("/api/sessions", json={"title": "x", "model_id": "a/text"})
    assert resp.status_code == 400
    assert "secret" not in resp.text
    assert cleanup.called
    assert client.get("/api/sessions").json() == []


def test_turn_is_saved_with_token_counts_and_messages_are_loaded(client):
    mock_create()
    client.post("/api/sessions", json={"title": "t", "model_id": "a/text"})
    items = respx.post(f"{WX}/v1/prompt_sessions/sess-1/entries/entry-1/chat_items").mock(return_value=httpx.Response(201))
    saved = client.post(
        "/api/sessions/sess-1/turns",
        json={"question": "Hello?", "answer": "Hi!", "prompt_tokens": 7, "completion_tokens": 3},
    )
    assert saved.status_code == 201
    sent = json.loads(items.calls[0].request.content)
    assert [(i["type"], i["content"], i["token_count"]) for i in sent] == [("question", "Hello?", 7), ("answer", "Hi!", 3)]

    respx.get(f"{WX}/v1/prompt_sessions/sess-1/entries/entry-1").mock(
        return_value=httpx.Response(
            200,
            json={
                "prompt": {
                    "chat_items": [
                        {"type": "question", "content": "Hello?"},
                        {"type": "answer", "content": "Hi!"},
                    ]
                }
            },
        )
    )
    messages = client.get("/api/sessions/sess-1/messages").json()
    assert messages == [{"role": "user", "content": "Hello?"}, {"role": "assistant", "content": "Hi!"}]


def test_rename_updates_watsonx_and_index(client):
    mock_create()
    client.post("/api/sessions", json={"title": "old", "model_id": "a/text"})
    patch = respx.patch(f"{WX}/v1/prompt_sessions/sess-1").mock(return_value=httpx.Response(200, json={}))
    resp = client.patch("/api/sessions/sess-1", json={"title": "new"})
    assert resp.status_code == 200 and resp.json()["title"] == "new"
    assert json.loads(patch.calls[0].request.content) == {"name": "new"}
    assert client.get("/api/sessions").json()[0]["title"] == "new"


def test_delete_removes_from_watsonx_and_index_even_if_already_gone(client):
    mock_create()
    client.post("/api/sessions", json={"title": "t", "model_id": "a/text"})
    respx.delete(f"{WX}/v1/prompt_sessions/sess-1").mock(return_value=httpx.Response(404, text="gone"))
    assert client.delete("/api/sessions/sess-1").status_code == 204
    assert client.get("/api/sessions").json() == []


def test_unknown_or_malformed_session_ids_are_404(client):
    assert client.get("/api/sessions/nope/messages").status_code == 404
    assert client.patch("/api/sessions/nope", json={"title": "x"}).status_code == 404
    assert client.delete("/api/sessions/nope").status_code == 404
    assert client.post("/api/sessions/nope/turns", json={"question": "q", "answer": "a"}).status_code == 404
    assert client.get("/api/sessions/bad id!/messages").status_code == 404


def test_validation(client):
    assert client.post("/api/sessions", json={"title": "", "model_id": "a/text"}).status_code == 422
    assert client.post("/api/sessions", json={"title": "x" * 81, "model_id": "a/text"}).status_code == 422
    assert client.post("/api/sessions", json={"title": "x", "model_id": "bad id!"}).status_code == 422
    assert client.post("/api/sessions", json={"title": "x", "mode": "other", "model_id": "a/text"}).status_code == 422
