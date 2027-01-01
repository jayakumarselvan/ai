import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import respx
from fastapi.testclient import TestClient

from app.documents import MAX_PDF_BYTES, MAX_TEXT_CHARS
from app.main import create_app

IAM = "https://iam.cloud.ibm.com/identity/token"
EXTRACTIONS = "https://ml.example.test/ml/v1/text/extractions"
JOB = "11111111-2222-3333-4444-555555555555"

ENV = {
    "WATSONX_API_KEY": "test-key",
    "WATSONX_URL": "https://ml.example.test",
    "WATSONX_WX_URL": "https://wx.example.test/wx",
    "WATSONX_PROJECT_ID": "project-1",
    "WATSONX_SPACE_ID": "space-1",
    "WATSONX_API_VERSION": "2025-02-06",
}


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

    async def connection_id(self) -> str:
        return "conn-1"

    async def bucket(self):
        return SimpleNamespace(bucket="bucket-1")


@contextmanager
def open_client(monkeypatch):
    """Start the app, then swap in the in-memory storage (startup creates the real one)."""
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    respx.post(IAM).mock(return_value=httpx.Response(200, json={"access_token": "tok", "expires_in": 3600}))
    with TestClient(create_app()) as client:
        fake = FakeStorage()
        client.app.state.storage = fake
        yield client, fake


def job_details(status: str, source: str = "", result: str = "") -> dict:
    return {
        "metadata": {"id": JOB},
        "entity": {
            "document_reference": {"location": {"file_name": source}},
            "results_reference": {"location": {"file_name": result}},
            "results": {"status": status},
        },
    }


@respx.mock
def test_upload_starts_an_extraction_job(monkeypatch):
    route = respx.post(EXTRACTIONS).mock(return_value=httpx.Response(201, json={"metadata": {"id": JOB}}))
    with open_client(monkeypatch) as (client, fake):
        resp = client.post("/api/documents", files={"file": ("a.pdf", b"%PDF-1.4 body", "application/pdf")})
    assert resp.status_code == 202
    assert resp.json() == {"id": JOB, "status": "running"}
    sent = json.loads(route.calls[0].request.content)
    assert sent["space_id"] == "space-1"
    assert sent["document_reference"]["connection"] == {"id": "conn-1"}
    assert sent["document_reference"]["location"]["file_name"] in fake.files
    assert sent["parameters"] == {"requested_outputs": ["md"]}


@respx.mock
def test_upload_rejects_bad_files(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        not_pdf = client.post("/api/documents", files={"file": ("a.pdf", b"hello", "application/pdf")})
        too_big = client.post("/api/documents", files={"file": ("a.pdf", b"%PDF-" + b"0" * MAX_PDF_BYTES, "application/pdf")})
    assert not_pdf.status_code == 415
    assert too_big.status_code == 413
    assert fake.files == {}


@respx.mock
def test_failed_job_start_removes_the_uploaded_file(monkeypatch):
    respx.post(EXTRACTIONS).mock(return_value=httpx.Response(500, text="secret detail"))
    with open_client(monkeypatch) as (client, fake):
        resp = client.post("/api/documents", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
    assert resp.status_code == 502
    assert "secret" not in resp.text
    assert fake.files == {}


@respx.mock
def test_status_running(monkeypatch):
    respx.get(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(200, json=job_details("running")))
    with open_client(monkeypatch) as (client, fake):
        resp = client.get(f"/api/documents/{JOB}")
    assert resp.json() == {"status": "running"}


@respx.mock
def test_status_completed_returns_text_and_cleans_up(monkeypatch):
    source, result = "chatbot/uploads/x.pdf", "chatbot/results/x.md"
    respx.get(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(200, json=job_details("completed", source, result)))
    delete = respx.delete(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(204))
    with open_client(monkeypatch) as (client, fake):
        fake.files = {source: b"%PDF-", result: ("a" * (MAX_TEXT_CHARS + 10)).encode()}
        body = client.get(f"/api/documents/{JOB}").json()
    assert body["status"] == "completed"
    assert len(body["text"]) == MAX_TEXT_CHARS
    assert body["truncated"] is True
    assert fake.files == {}
    assert delete.calls[0].request.url.params["hard_delete"] == "true"


@respx.mock
def test_status_never_reads_files_outside_the_app_prefix(monkeypatch):
    respx.get(f"{EXTRACTIONS}/{JOB}").mock(
        return_value=httpx.Response(200, json=job_details("completed", "other/secret.pdf", "other/secret.md"))
    )
    respx.delete(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(204))
    with open_client(monkeypatch) as (client, fake):
        fake.files = {"other/secret.md": b"private"}
        body = client.get(f"/api/documents/{JOB}").json()
    assert body == {"status": "failed"}
    assert fake.files == {"other/secret.md": b"private"}


@respx.mock
def test_status_failed_is_generic(monkeypatch):
    respx.get(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(200, json=job_details("failed")))
    respx.delete(f"{EXTRACTIONS}/{JOB}").mock(return_value=httpx.Response(204))
    with open_client(monkeypatch) as (client, fake):
        resp = client.get(f"/api/documents/{JOB}")
    assert resp.json() == {"status": "failed"}


@respx.mock
def test_status_rejects_bad_job_id(monkeypatch):
    with open_client(monkeypatch) as (client, fake):
        resp = client.get("/api/documents/bad id!")
    assert resp.status_code in (404, 422)
