"""Chat with my docs: a knowledge base of files in the space's COS bucket, an AutoAI RAG run that builds and
deploys a RAG pattern from them, and a chat route that streams answers from the deployed pattern.

AutoAI RAG runs are billed by watsonx.ai. Nothing here starts a run except POST /api/kb/runs.
Runs are read from watsonx.ai itself, so no local database is involved.
"""

import json
import os
import re
from collections.abc import AsyncIterator
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.cos import SpaceStorage
from app.documents import JOB_ID_PATTERN, reference, storage
from app.watsonx import WatsonxClient, WatsonxError

router = APIRouter(prefix="/api")

DOC_PREFIX = "chatbot/kb/docs/"
BENCHMARK_KEY = "chatbot/kb/benchmark/benchmark.json"
RESULTS_PATH = "results_autoai"
DOC_EXTENSIONS = {".pdf", ".html", ".docx", ".md", ".txt", ".pptx"}
MAX_DOCS = 20
MAX_DOC_BYTES = 20 * 1024 * 1024
MAX_BENCHMARK_BYTES = 1024 * 1024
MAX_BENCHMARK_ITEMS = 200
# Cost control: the docs recommend 4 to 20 patterns, each one is billed.
MAX_RAG_PATTERNS = 4
HARDWARE_NAME = "L"
DOC_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,99}$"
DEPLOYMENT_ID_PATTERN = re.compile(r"^[-0-9a-z]{8,128}$")
MAX_RAG_TEXT = 20_000

RunId = Annotated[str, Path(pattern=JOB_ID_PATTERN)]


class BenchmarkItem(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    correct_answer: str = Field(min_length=1, max_length=5_000)
    correct_answer_document_ids: list[str] = Field(min_length=1, max_length=MAX_DOCS)


Benchmark = TypeAdapter(Annotated[list[BenchmarkItem], Field(min_length=1, max_length=MAX_BENCHMARK_ITEMS)])


class RunRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")
    metric: Literal["faithfulness", "answer_correctness"] = "faithfulness"


class RagMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_RAG_TEXT)


class RagChatRequest(BaseModel):
    run_id: str = Field(pattern=JOB_ID_PATTERN)
    messages: list[RagMessage] = Field(min_length=1, max_length=40)


def client_of(request: Request) -> WatsonxClient:
    return request.app.state.watsonx


def space_of(request: Request) -> str:
    return request.app.state.settings.watsonx_space_id


async def list_documents(store: SpaceStorage) -> list[dict]:
    return [{"name": key.removeprefix(DOC_PREFIX), "size": size} for key, size in await store.list(DOC_PREFIX) if key != DOC_PREFIX]


# ---- files -------------------------------------------------------------------------------------------------


@router.post("/kb/files", status_code=201)
async def upload_kb_file(file: UploadFile, kind: Annotated[Literal["document", "benchmark"], Form()], request: Request) -> dict:
    store = storage(request)

    if kind == "benchmark":
        data = await file.read(MAX_BENCHMARK_BYTES + 1)
        if len(data) > MAX_BENCHMARK_BYTES:
            raise HTTPException(413, "The benchmark file is larger than 1 MB.")
        try:
            items = Benchmark.validate_json(data)
        except ValidationError as exc:
            raise HTTPException(
                400,
                "The benchmark must be a JSON list of objects with question, correct_answer and correct_answer_document_ids.",
            ) from exc
        clean = json.dumps([item.model_dump() for item in items]).encode()
        await store.upload(BENCHMARK_KEY, clean, "application/json")
        return {"kind": "benchmark", "name": "benchmark.json", "size": len(clean), "questions": len(items)}

    name = os.path.basename(file.filename or "")
    extension = os.path.splitext(name)[1].lower()
    if not re.match(DOC_NAME_PATTERN, name):
        raise HTTPException(400, "File names may only use letters, digits, spaces, dots, dashes and underscores.")
    if extension not in DOC_EXTENSIONS:
        raise HTTPException(415, "Supported files are PDF, HTML, DOCX, MD, TXT and PPTX.")
    data = await file.read(MAX_DOC_BYTES + 1)
    if len(data) > MAX_DOC_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB.")
    if (extension == ".pdf" and not data.startswith(b"%PDF-")) or (extension in {".docx", ".pptx"} and not data.startswith(b"PK")):
        raise HTTPException(415, "The file content does not match its type.")

    existing = {doc["name"] for doc in await list_documents(store)}
    if name not in existing and len(existing) >= MAX_DOCS:
        raise HTTPException(400, f"A knowledge base can hold up to {MAX_DOCS} files.")
    await store.upload(f"{DOC_PREFIX}{name}", data, "application/octet-stream")
    return {"kind": "document", "name": name, "size": len(data)}


@router.get("/kb/files")
async def list_kb_files(request: Request) -> dict:
    store = storage(request)
    benchmark = [size for key, size in await store.list(BENCHMARK_KEY) if key == BENCHMARK_KEY]
    return {
        "documents": await list_documents(store),
        "benchmark": {"name": "benchmark.json", "size": benchmark[0]} if benchmark else None,
    }


@router.delete("/kb/files/{kind}/{name}", status_code=204)
async def delete_kb_file(
    kind: Literal["document", "benchmark"], name: Annotated[str, Path(pattern=DOC_NAME_PATTERN)], request: Request
) -> None:
    store = storage(request)
    await store.delete(BENCHMARK_KEY if kind == "benchmark" else f"{DOC_PREFIX}{name}")


# ---- runs --------------------------------------------------------------------------------------------------


def inference_deployment_id(entity: dict) -> str | None:
    for result in entity.get("results", []):
        found = result.get("context", {}).get("deployment", {}).get("inference_service", {}).get("deployment_id")
        if found and DEPLOYMENT_ID_PATTERN.match(found):
            return found
    return None


def summarize(item: dict, detail: bool = False) -> dict:
    meta, entity = item.get("metadata", {}), item.get("entity", {})
    status = entity.get("status", {})
    out = {
        "id": meta.get("id"),
        "name": meta.get("name") or entity.get("name"),
        "state": status.get("state"),
        "created_at": meta.get("created_at"),
        "deployed": inference_deployment_id(entity) is not None,
    }
    if detail:
        out["step"] = status.get("step")
        errors = status.get("failure", {}).get("errors", [])
        out["failure"] = errors[0].get("message") if errors else None
        out["patterns"] = [
            {
                "name": result.get("context", {}).get("rag_pattern", {}).get("name"),
                "metrics": {m.get("metric_name"): m.get("mean") for m in result.get("metrics", {}).get("test_data", [])},
                "deployed": bool(result.get("context", {}).get("deployment", {}).get("inference_service", {}).get("deployment_id")),
            }
            for result in entity.get("results", [])
        ]
    return out


async def hardware_spec(client: WatsonxClient, space_id: str) -> dict:
    resp = await client.request("GET", "dp", "/v2/hardware_specifications", params={"space_id": space_id})
    for item in resp.json().get("resources", []):
        if item.get("metadata", {}).get("name") == HARDWARE_NAME:
            return {"id": item["metadata"]["asset_id"], "name": HARDWARE_NAME}
    raise HTTPException(503, "The required hardware specification is not available in this space.")


@router.post("/kb/runs", status_code=202)
async def start_run(body: RunRequest, request: Request) -> dict:
    """Start a billed AutoAI RAG run over the uploaded files."""
    store = storage(request)
    client, space_id = client_of(request), space_of(request)

    docs = await list_documents(store)
    if not docs:
        raise HTTPException(400, "Upload at least one document first.")
    if not await store.list(BENCHMARK_KEY):
        raise HTTPException(400, "Upload a benchmark file first.")
    items = Benchmark.validate_json(await store.download(BENCHMARK_KEY))
    names = {doc["name"] for doc in docs}
    if any(doc_id not in names for item in items for doc_id in item.correct_answer_document_ids):
        raise HTTPException(400, "The benchmark refers to files that are not uploaded.")

    connection_id = await store.connection_id()
    bucket = (await store.bucket()).bucket
    resp = await client.request(
        "POST",
        "ml",
        "/ml/v1/autoai/rags",
        json={
            "name": body.name,
            "space_id": space_id,
            "hardware_spec": await hardware_spec(client, space_id),
            "results_reference": {"type": "container", "location": {"path": RESULTS_PATH}},
            "input_data_references": [reference(connection_id, bucket, f"{DOC_PREFIX}{doc['name']}") for doc in docs],
            "test_data_references": [reference(connection_id, bucket, BENCHMARK_KEY)],
            "parameters": {
                "constraints": {"max_number_of_rag_patterns": MAX_RAG_PATTERNS},
                "optimization": {"metrics": [body.metric]},
                "deployment": {"inference_service": {"auto_deploy": True, "space_id": space_id}},
            },
        },
    )
    return {"id": resp.json()["metadata"]["id"], "state": "queued"}


@router.get("/kb/runs")
async def list_runs(request: Request) -> list[dict]:
    resp = await client_of(request).request("GET", "ml", "/ml/v1/autoai/rags", params={"space_id": space_of(request)})
    return [summarize(item) for item in resp.json().get("resources", [])]


@router.get("/kb/runs/{run_id}")
async def get_run(run_id: RunId, request: Request) -> JSONResponse:
    resp = await client_of(request).request("GET", "ml", f"/ml/v1/autoai/rags/{run_id}", params={"space_id": space_of(request)})
    return JSONResponse(summarize(resp.json(), detail=True))


@router.delete("/kb/runs/{run_id}", status_code=204)
async def delete_run(run_id: RunId, request: Request) -> None:
    """Cancel or delete a run, and remove its deployment so nothing keeps running."""
    client, space_id = client_of(request), space_of(request)
    run = await client.request("GET", "ml", f"/ml/v1/autoai/rags/{run_id}", params={"space_id": space_id})
    deployment = inference_deployment_id(run.json().get("entity", {}))
    if deployment:
        await client.request("DELETE", "ml", f"/ml/v4/deployments/{deployment}", params={"space_id": space_id})
    await client.request("DELETE", "ml", f"/ml/v1/autoai/rags/{run_id}", params={"space_id": space_id, "hard_delete": "true"})


# ---- chat --------------------------------------------------------------------------------------------------


@router.post("/chat/rag")
async def chat_rag(body: RagChatRequest, request: Request) -> StreamingResponse:
    client, space_id = client_of(request), space_of(request)
    run = await client.request("GET", "ml", f"/ml/v1/autoai/rags/{body.run_id}", params={"space_id": space_id})
    deployment = inference_deployment_id(run.json().get("entity", {}))
    if deployment is None:
        raise HTTPException(409, "This run has no deployed pattern yet.")

    lines = client.stream_lines(
        "POST",
        "ml",
        f"/ml/v4/deployments/{deployment}/ai_service_stream",
        json={"messages": [m.model_dump() for m in body.messages]},
    )
    # Read the first line before answering so an upstream failure becomes a normal error response.
    first = await anext(lines, None)

    async def relay() -> AsyncIterator[str]:
        try:
            if first is not None:
                yield f"{first}\n"
            async for line in lines:
                yield f"{line}\n"
        except WatsonxError:
            error = json.dumps({"error": "watsonx.ai stream failed."})
            yield f"event: error\ndata: {error}\n\n"

    return StreamingResponse(relay(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
