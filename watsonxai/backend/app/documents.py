"""PDF quick-ask: upload a PDF, let watsonx.ai extract its text, hand the text back to the browser.

Files live in the space's COS bucket only while the job runs. After the text is read (or the job fails)
the uploaded file, the result file and the extraction job are deleted.
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse

from app.cos import SpaceStorage
from app.watsonx import WatsonxClient

logger = logging.getLogger("documents")

router = APIRouter(prefix="/api")

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 60_000
UPLOAD_PREFIX = "chatbot/uploads/"
RESULT_PREFIX = "chatbot/results/"
JOB_ID_PATTERN = r"^[A-Za-z0-9-]{8,64}$"
RUNNING_STATUSES = {"submitted", "uploading", "running", "downloading", "downloaded"}


def storage(request: Request) -> SpaceStorage:
    store: SpaceStorage = request.app.state.storage
    if not store.configured:
        raise HTTPException(503, "Document upload is not configured.")
    return store


def reference(connection_id: str, bucket: str, key: str) -> dict:
    return {"type": "connection_asset", "connection": {"id": connection_id}, "location": {"file_name": key, "bucket": bucket}}


async def cleanup_files(store: SpaceStorage, keys: list[str]) -> None:
    """Best effort. Nothing here may fail the request."""
    for key in keys:
        try:
            await store.delete(key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not delete a stored file error=%s", type(exc).__name__)


async def cleanup(client: WatsonxClient, store: SpaceStorage, space_id: str, job_id: str, keys: list[str]) -> None:
    await cleanup_files(store, keys)
    try:
        await client.request("DELETE", "ml", f"/ml/v1/text/extractions/{job_id}", params={"space_id": space_id, "hard_delete": "true"})
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not delete an extraction job error=%s", type(exc).__name__)


@router.post("/documents", status_code=202)
async def upload_document(file: UploadFile, request: Request) -> dict:
    store = storage(request)
    client: WatsonxClient = request.app.state.watsonx
    space_id = request.app.state.settings.watsonx_space_id

    data = await file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "The PDF is larger than 10 MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "Only PDF files are supported.")

    doc_id = uuid.uuid4().hex
    source_key = f"{UPLOAD_PREFIX}{doc_id}.pdf"
    result_key = f"{RESULT_PREFIX}{doc_id}.md"
    await store.upload(source_key, data, "application/pdf")
    try:
        connection_id = await store.connection_id()
        bucket = (await store.bucket()).bucket
        resp = await client.request(
            "POST",
            "ml",
            "/ml/v1/text/extractions",
            json={
                "space_id": space_id,
                "document_reference": reference(connection_id, bucket, source_key),
                "results_reference": reference(connection_id, bucket, result_key),
                "parameters": {"requested_outputs": ["md"]},
            },
        )
    except Exception:
        await cleanup_files(store, [source_key])
        raise
    return {"id": resp.json()["metadata"]["id"], "status": "running"}


@router.get("/documents/{job_id}")
async def document_status(job_id: Annotated[str, Path(pattern=JOB_ID_PATTERN)], request: Request) -> JSONResponse:
    store = storage(request)
    client: WatsonxClient = request.app.state.watsonx
    space_id = request.app.state.settings.watsonx_space_id

    resp = await client.request("GET", "ml", f"/ml/v1/text/extractions/{job_id}", params={"space_id": space_id})
    entity = resp.json().get("entity", {})
    status = entity.get("results", {}).get("status")

    if status in RUNNING_STATUSES:
        return JSONResponse({"status": "running"})

    # Only files this app wrote are ever read or deleted.
    keys = [
        key
        for key, prefix in (
            (entity.get("document_reference", {}).get("location", {}).get("file_name", ""), UPLOAD_PREFIX),
            (entity.get("results_reference", {}).get("location", {}).get("file_name", ""), RESULT_PREFIX),
        )
        if key.startswith(prefix) and ".." not in key
    ]

    if status != "completed":
        logger.error("Text extraction did not complete status=%s", status)
        await cleanup(client, store, space_id, job_id, keys)
        return JSONResponse({"status": "failed"})

    result_keys = [key for key in keys if key.startswith(RESULT_PREFIX)]
    if not result_keys:
        await cleanup(client, store, space_id, job_id, keys)
        return JSONResponse({"status": "failed"})
    text = (await store.download(result_keys[0])).decode("utf-8", errors="replace")
    await cleanup(client, store, space_id, job_id, keys)
    return JSONResponse({"status": "completed", "text": text[:MAX_TEXT_CHARS], "truncated": len(text) > MAX_TEXT_CHARS})
