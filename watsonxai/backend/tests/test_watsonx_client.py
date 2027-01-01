import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.watsonx import WatsonxClient, WatsonxError

ENV = {
    "WATSONX_API_KEY": "test-key",
    "WATSONX_URL": "https://ml.example.test",
    "WATSONX_WX_URL": "https://wx.example.test/wx",
    "WATSONX_PROJECT_ID": "project-1",
    "WATSONX_SPACE_ID": "space-1",
    "WATSONX_API_VERSION": "2025-02-06",
}
IAM = "https://iam.cloud.ibm.com/identity/token"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)


def iam_ok(expires_in: int = 3600) -> httpx.Response:
    return httpx.Response(200, json={"access_token": "tok", "expires_in": expires_in})


@respx.mock
async def test_token_is_cached_between_requests():
    iam = respx.post(IAM).mock(return_value=iam_ok())
    respx.get("https://ml.example.test/ml/v1/ping").mock(return_value=httpx.Response(200, json={}))
    client = WatsonxClient(Settings())
    await client.request("GET", "ml", "/ml/v1/ping")
    await client.request("GET", "ml", "/ml/v1/ping")
    assert iam.call_count == 1
    await client.aclose()


@respx.mock
async def test_token_is_refreshed_when_about_to_expire():
    iam = respx.post(IAM).mock(return_value=iam_ok(expires_in=30))
    respx.get("https://ml.example.test/ml/v1/ping").mock(return_value=httpx.Response(200, json={}))
    client = WatsonxClient(Settings())
    await client.request("GET", "ml", "/ml/v1/ping")
    await client.request("GET", "ml", "/ml/v1/ping")
    assert iam.call_count == 2
    await client.aclose()


@respx.mock
async def test_request_adds_bearer_and_version_for_ml_only():
    respx.post(IAM).mock(return_value=iam_ok())
    ml = respx.get("https://ml.example.test/ml/v1/ping").mock(return_value=httpx.Response(200, json={}))
    wx = respx.get("https://wx.example.test/wx/v1/prompts").mock(return_value=httpx.Response(200, json={}))
    client = WatsonxClient(Settings())
    await client.request("GET", "ml", "/ml/v1/ping")
    await client.request("GET", "wx", "/v1/prompts", params={"project_id": "project-1"})
    assert ml.calls[0].request.headers["Authorization"] == "Bearer tok"
    assert ml.calls[0].request.url.params["version"] == "2025-02-06"
    assert "version" not in wx.calls[0].request.url.params
    await client.aclose()


@respx.mock
async def test_upstream_error_raises_watsonx_error():
    respx.post(IAM).mock(return_value=iam_ok())
    respx.get("https://ml.example.test/ml/v1/ping").mock(return_value=httpx.Response(404, text="secret detail"))
    client = WatsonxClient(Settings())
    with pytest.raises(WatsonxError) as info:
        await client.request("GET", "ml", "/ml/v1/ping")
    assert info.value.status_code == 404
    await client.aclose()


@respx.mock
async def test_stream_lines_yields_sse_lines():
    respx.post(IAM).mock(return_value=iam_ok())
    respx.post("https://ml.example.test/ml/v1/text/chat_stream").mock(
        return_value=httpx.Response(200, text="id: 1\nevent: message\ndata: {}\n\n")
    )
    client = WatsonxClient(Settings())
    lines = [line async for line in client.stream_lines("POST", "ml", "/ml/v1/text/chat_stream", json={})]
    assert "data: {}" in lines
    await client.aclose()


@respx.mock
def test_app_health_and_generic_error_mapping():
    respx.post(IAM).mock(return_value=iam_ok())
    respx.get("https://ml.example.test/ml/v1/missing").mock(return_value=httpx.Response(404, text="secret detail"))
    respx.get("https://ml.example.test/ml/v1/boom").mock(return_value=httpx.Response(500, text="secret detail"))
    app = create_app()

    @app.get("/test/{name}")
    async def probe(name: str):
        resp = await app.state.watsonx.request("GET", "ml", f"/ml/v1/{name}")
        return resp.json()

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/health/watsonx").json() == {"status": "ok"}
        missing = client.get("/test/missing")
        assert missing.status_code == 404
        assert "secret" not in missing.text
        boom = client.get("/test/boom")
        assert boom.status_code == 502
        assert "secret" not in boom.text
