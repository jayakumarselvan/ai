import json

import httpx
import respx
from fastapi.testclient import TestClient

from app.main import create_app

IAM = "https://iam.cloud.ibm.com/identity/token"
CHAT = "https://ml.example.test/ml/v1/text/chat_stream"
SPECS = "https://ml.example.test/ml/v1/foundation_model_specs"

ENV = {
    "WATSONX_API_KEY": "test-key",
    "WATSONX_URL": "https://ml.example.test",
    "WATSONX_WX_URL": "https://wx.example.test/wx",
    "WATSONX_PROJECT_ID": "project-1",
    "WATSONX_API_VERSION": "2025-02-06",
}


def make_client(monkeypatch) -> TestClient:
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    respx.post(IAM).mock(return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600}))
    return TestClient(create_app())


@respx.mock
def test_models_are_mapped_with_image_support(monkeypatch):
    route = respx.get(SPECS).mock(
        return_value=httpx.Response(
            200,
            json={
                "resources": [
                    {"model_id": "a/text", "label": "Text", "provider": "A", "functions": [{"id": "text_chat"}]},
                    {
                        "model_id": "b/vision",
                        "label": "Vision",
                        "provider": "B",
                        "functions": [{"id": "text_chat"}, {"id": "image_chat"}],
                    },
                ]
            },
        )
    )
    with make_client(monkeypatch) as client:
        models = client.get("/api/models").json()
    assert route.calls[0].request.url.params["filters"] == "function_text_chat"
    assert [(m["model_id"], m["supports_images"]) for m in models] == [("a/text", False), ("b/vision", True)]


@respx.mock
def test_chat_stream_relays_events_and_injects_project(monkeypatch):
    route = respx.post(CHAT).mock(
        return_value=httpx.Response(200, text='id: 1\nevent: message\ndata: {"x":1}\n\nid: 2\nevent: message\ndata: {"x":2}\n\n')
    )
    with make_client(monkeypatch) as client:
        resp = client.post(
            "/api/chat/stream",
            json={"model_id": "a/text", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert 'data: {"x":1}' in resp.text and 'data: {"x":2}' in resp.text
    sent = json.loads(route.calls[0].request.content)
    assert sent["project_id"] == "project-1"
    assert sent["model_id"] == "a/text"
    assert sent["temperature"] == 0.5
    assert "max_tokens" not in sent


@respx.mock
def test_chat_stream_upstream_rejection_is_a_normal_error(monkeypatch):
    respx.post(CHAT).mock(return_value=httpx.Response(400, text="secret detail"))
    with make_client(monkeypatch) as client:
        resp = client.post("/api/chat/stream", json={"model_id": "a/text", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 400
    assert "secret" not in resp.text


@respx.mock
def test_chat_request_validation(monkeypatch):
    with make_client(monkeypatch) as client:
        bad_model = client.post("/api/chat/stream", json={"model_id": "bad model!", "messages": [{"role": "user", "content": "hi"}]})
        no_messages = client.post("/api/chat/stream", json={"model_id": "a/text", "messages": []})
        bad_role = client.post("/api/chat/stream", json={"model_id": "a/text", "messages": [{"role": "tool", "content": "hi"}]})
        hot = client.post(
            "/api/chat/stream",
            json={"model_id": "a/text", "messages": [{"role": "user", "content": "hi"}], "temperature": 5},
        )
    assert bad_model.status_code == 422
    assert no_messages.status_code == 422
    assert bad_role.status_code == 422
    assert hot.status_code == 422


PNG = "data:image/png;base64,iVBORw0KGgo="


def image_message(url: str = PNG, role: str = "user") -> dict:
    return {
        "role": role,
        "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}],
    }


@respx.mock
def test_chat_stream_forwards_image_content(monkeypatch):
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, text='data: {"x":1}\n\n'))
    with make_client(monkeypatch) as client:
        resp = client.post("/api/chat/stream", json={"model_id": "b/vision", "messages": [image_message()]})
    assert resp.status_code == 200
    sent = json.loads(route.calls[0].request.content)
    assert sent["messages"][0]["content"] == [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": PNG}},
    ]


@respx.mock
def test_chat_request_rejects_bad_images(monkeypatch):
    def status(messages: list[dict]) -> int:
        return client.post("/api/chat/stream", json={"model_id": "b/vision", "messages": messages}).status_code

    with make_client(monkeypatch) as client:
        assert status([image_message("data:image/svg+xml;base64,AAAA")]) == 422
        assert status([image_message("https://example.com/a.png")]) == 422
        assert status([image_message(f"data:image/png;base64,{'A' * 5_600_000}")]) == 422
        assert status([image_message(role="assistant")]) == 422
        assert status([image_message()] * 5) == 422


@respx.mock
def test_chat_accepts_long_document_context(monkeypatch):
    respx.post(CHAT).mock(return_value=httpx.Response(200, text='data: {"x":1}\n\n'))
    with make_client(monkeypatch) as client:
        ok = client.post("/api/chat/stream", json={"model_id": "a/text", "messages": [{"role": "user", "content": "a" * 70_000}]})
        too_long = client.post("/api/chat/stream", json={"model_id": "a/text", "messages": [{"role": "user", "content": "a" * 80_001}]})
    assert ok.status_code == 200
    assert too_long.status_code == 422
