import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import respx
from fastapi.testclient import TestClient

from app.kb import BENCHMARK_KEY, DOC_PREFIX, MAX_DOCS, MAX_RAG_PATTERNS
from app.main import create_app

IAM = "https://iam.cloud.ibm.com/identity/token"
ML = "https://ml.example.test"
DP = "https://wx.example.test"
RUNS = f"{ML}/ml/v1/autoai/rags"
RUN = "11111111-2222-3333-4444-555555555555"
DEPLOYMENT = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

ENV = {
    "WATSONX_API_KEY": "test-key",
    "WATSONX_URL": ML,
    "WATSONX_WX_URL": f"{DP}/wx",
    "WATSONX_PROJECT_ID": "project-1",
    "WATSONX_SPACE_ID": "space-1",
    "WATSONX_API_VERSION": "2025-02-06",
}

BENCHMARK = [{"question": "Q?", "correct_answer": "A", "correct_answer_document_ids": ["a.txt"]}]


class FakeStorage:
    """Stands in for SpaceStorage. Keeps files in memory."""

    configured = True

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def upload(self, key: str, data: bytes, content_type: str) -> None:
        self.files[key] = data

    async def download(self, key: str) -> bytes:
        return self.files[key]

    async def delete(self, key: str) -> None:
        self.files.pop(key, None)

    async def list(self, prefix: str) -> list[tuple[str, int]]:
        return [(key, len(data)) for key, data in self.files.items() if key.startswith(prefix)]

    async def connection_id(self) -> str:
        return "conn-1"

    async def bucket(self):
        return SimpleNamespace(bucket="bucket-1")


@contextmanager
def open_client(monkeypatch):
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    respx.post(IAM).mock(return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600}))
    with TestClient(create_app()) as client:
        fake = FakeStorage()
        client.app.state.storage = fake
        yield client, fake


def run_item(state="completed", deployment=DEPLOYMENT) -> dict:
    result = {
        "metrics": {"test_data": [{"metric_name": "faithfulness", "mean": 0.9}]},
        "context": {"rag_pattern": {"name": "Pattern1"}},
    }
    if deployment:
        result["context"]["deployment"] = {"inference_service": {"deployment_id": deployment}}
    return {
        "metadata": {"id": RUN, "name": "my run", "created_at": "2026-01-01T00:00:00Z"},
        "entity": {"status": {"state": state, "step": "done"}, "results": [result]},
    }


@respx.mock
def test_upload_list_and_delete_documents(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        ok = client.post("/api/kb/files", data={"kind": "document"}, files={"file": ("a.txt", b"hello", "text/plain")})
        listing = client.get("/api/kb/files").json()
        deleted = client.delete("/api/kb/files/document/a.txt")
        after = client.get("/api/kb/files").json()
    assert ok.status_code == 201
    assert listing == {"documents": [{"name": "a.txt", "size": 5}], "benchmark": None}
    assert deleted.status_code == 204
    assert after["documents"] == []
    assert fake.files == {}


@respx.mock
def test_upload_rejects_bad_documents(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        def send(name, data):
            return client.post("/api/kb/files", data={"kind": "document"}, files={"file": (name, data, "application/octet-stream")})

        assert send("a.exe", b"x").status_code == 415
        assert send("a.pdf", b"not a pdf").status_code == 415
        assert send("a.docx", b"not a zip").status_code == 415
        assert send("bad;name.txt", b"x").status_code == 400
        assert send("../a.txt", b"x").status_code == 201  # path parts are stripped
    assert list(fake.files) == [f"{DOC_PREFIX}a.txt"]


@respx.mock
def test_upload_limits_the_number_of_documents(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        fake.files = {f"{DOC_PREFIX}f{i}.txt": b"x" for i in range(MAX_DOCS)}
        full = client.post("/api/kb/files", data={"kind": "document"}, files={"file": ("new.txt", b"x", "text/plain")})
        replace = client.post("/api/kb/files", data={"kind": "document"}, files={"file": ("f0.txt", b"y", "text/plain")})
    assert full.status_code == 400
    assert replace.status_code == 201


@respx.mock
def test_benchmark_is_validated_and_stored(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        bad = client.post("/api/kb/files", data={"kind": "benchmark"}, files={"file": ("b.json", b'[{"question": "x"}]', "application/json")})
        not_json = client.post("/api/kb/files", data={"kind": "benchmark"}, files={"file": ("b.json", b"nope", "application/json")})
        good = client.post("/api/kb/files", data={"kind": "benchmark"}, files={"file": ("b.json", json.dumps(BENCHMARK).encode(), "application/json")})
        listing = client.get("/api/kb/files").json()
    assert bad.status_code == 400
    assert not_json.status_code == 400
    assert good.status_code == 201
    assert good.json()["questions"] == 1
    assert listing["benchmark"]["name"] == "benchmark.json"
    assert json.loads(fake.files[BENCHMARK_KEY]) == BENCHMARK


def ready(fake: FakeStorage) -> None:
    fake.files[f"{DOC_PREFIX}a.txt"] = b"hello"
    fake.files[BENCHMARK_KEY] = json.dumps(BENCHMARK).encode()


@respx.mock
def test_start_run_builds_the_request_from_uploaded_files(monkeypatch):
    respx.get(f"{DP}/v2/hardware_specifications").mock(
        return_value=httpx.Response(200, json={"resources": [{"metadata": {"name": "L", "asset_id": "hw-1"}}]})
    )
    route = respx.post(RUNS).mock(return_value=httpx.Response(202, json={"metadata": {"id": RUN}}))
    with open_client(monkeypatch) as (client, fake):
        ready(fake)
        resp = client.post("/api/kb/runs", json={"name": "my run", "metric": "answer_correctness"})
    assert resp.status_code == 202
    assert resp.json()["id"] == RUN
    sent = json.loads(route.calls[0].request.content)
    assert sent["space_id"] == "space-1"
    assert sent["hardware_spec"] == {"id": "hw-1", "name": "L"}
    assert sent["input_data_references"][0]["location"] == {"file_name": f"{DOC_PREFIX}a.txt", "bucket": "bucket-1"}
    assert sent["test_data_references"][0]["location"]["file_name"] == BENCHMARK_KEY
    assert sent["parameters"]["constraints"]["max_number_of_rag_patterns"] == MAX_RAG_PATTERNS
    assert sent["parameters"]["optimization"] == {"metrics": ["answer_correctness"]}
    assert sent["parameters"]["deployment"]["inference_service"] == {"auto_deploy": True, "space_id": "space-1"}


@respx.mock
def test_start_run_needs_documents_benchmark_and_matching_names(monkeypatch):
    route = respx.post(RUNS).mock(return_value=httpx.Response(202, json={"metadata": {"id": RUN}}))
    with open_client(monkeypatch) as (client, fake):
        no_docs = client.post("/api/kb/runs", json={"name": "r"})
        fake.files[f"{DOC_PREFIX}a.txt"] = b"hello"
        no_benchmark = client.post("/api/kb/runs", json={"name": "r"})
        fake.files[BENCHMARK_KEY] = json.dumps([{**BENCHMARK[0], "correct_answer_document_ids": ["missing.txt"]}]).encode()
        mismatch = client.post("/api/kb/runs", json={"name": "r"})
        bad_name = client.post("/api/kb/runs", json={"name": "bad;name"})
    assert [no_docs.status_code, no_benchmark.status_code, mismatch.status_code, bad_name.status_code] == [400, 400, 400, 422]
    assert route.call_count == 0


@respx.mock
def test_list_and_get_runs_return_condensed_data(monkeypatch):
    respx.get(RUNS).mock(return_value=httpx.Response(200, json={"resources": [run_item()]}))
    respx.get(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(200, json=run_item()))
    with open_client(monkeypatch) as (client, _):
        listing = client.get("/api/kb/runs").json()
        detail = client.get(f"/api/kb/runs/{RUN}").json()
    assert listing == [{"id": RUN, "name": "my run", "state": "completed", "created_at": "2026-01-01T00:00:00Z", "deployed": True}]
    assert detail["failure"] is None
    assert detail["patterns"] == [{"name": "Pattern1", "metrics": {"faithfulness": 0.9}, "deployed": True}]
    assert DEPLOYMENT not in json.dumps(detail)


@respx.mock
def test_delete_run_removes_the_deployment_first(monkeypatch):
    respx.get(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(200, json=run_item()))
    deployment = respx.delete(f"{ML}/ml/v4/deployments/{DEPLOYMENT}").mock(return_value=httpx.Response(204))
    run = respx.delete(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(204))
    with open_client(monkeypatch) as (client, _):
        resp = client.delete(f"/api/kb/runs/{RUN}")
    assert resp.status_code == 204
    assert deployment.call_count == 1
    assert run.calls[0].request.url.params["hard_delete"] == "true"


@respx.mock
def test_chat_rag_streams_from_the_deployment(monkeypatch):
    respx.get(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(200, json=run_item()))
    stream = respx.post(f"{ML}/ml/v4/deployments/{DEPLOYMENT}/ai_service_stream").mock(
        return_value=httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n', headers={"content-type": "text/event-stream"})
    )
    with open_client(monkeypatch) as (client, _):
        resp = client.post("/api/chat/rag", json={"run_id": RUN, "messages": [{"role": "user", "content": "hello"}]})
    assert resp.status_code == 200
    assert '"Hi"' in resp.text
    assert json.loads(stream.calls[0].request.content) == {"messages": [{"role": "user", "content": "hello"}]}


@respx.mock
def test_chat_rag_needs_a_deployed_pattern_and_valid_input(monkeypatch):
    respx.get(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(200, json=run_item(state="running", deployment=None)))
    with open_client(monkeypatch) as (client, _):
        undeployed = client.post("/api/chat/rag", json={"run_id": RUN, "messages": [{"role": "user", "content": "hi"}]})
        system_role = client.post("/api/chat/rag", json={"run_id": RUN, "messages": [{"role": "system", "content": "hi"}]})
        bad_id = client.post("/api/chat/rag", json={"run_id": "../x", "messages": [{"role": "user", "content": "hi"}]})
    assert undeployed.status_code == 409
    assert system_role.status_code == 422
    assert bad_id.status_code == 422


@respx.mock
def test_failed_run_reports_the_reason_without_the_trace(monkeypatch):
    failed = run_item(state="failed", deployment=None)
    failed["entity"]["results"] = []
    failed["entity"]["status"]["failure"] = {"trace": "abc123", "errors": [{"code": "billing_error", "message": "Failed to start billing"}]}
    respx.get(f"{RUNS}/{RUN}").mock(return_value=httpx.Response(200, json=failed))
    with open_client(monkeypatch) as (client, _):
        detail = client.get(f"/api/kb/runs/{RUN}").json()
    assert detail["state"] == "failed"
    assert detail["failure"] == "Failed to start billing"
    assert "abc123" not in json.dumps(detail)
