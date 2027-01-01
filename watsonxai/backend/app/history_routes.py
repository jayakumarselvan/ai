import re
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.history import HistoryStore
from app.routes import MODEL_ID_PATTERN, watsonx
from app.watsonx import WatsonxError

router = APIRouter(prefix="/api/sessions")

SESSION_ID_PATTERN = r"^[A-Za-z0-9-]{1,100}$"


class SessionCreate(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    mode: Literal["chat", "rag"] = "chat"
    model_id: str = Field(pattern=MODEL_ID_PATTERN)


class SessionRename(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class TurnCreate(BaseModel):
    question: str = Field(min_length=1, max_length=20000)
    answer: str = Field(min_length=1, max_length=100000)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


def store(request: Request) -> HistoryStore:
    return request.app.state.history


def project_params(request: Request) -> dict[str, str]:
    return {"project_id": request.app.state.settings.watsonx_project_id}


def summary(doc: dict[str, Any]) -> dict[str, Any]:
    return {"id": doc["_id"], "title": doc["title"], "mode": doc["mode"], "updated_at": doc["updated_at"]}


async def require_session(request: Request, session_id: str) -> dict[str, Any]:
    if not _valid_id(session_id):
        raise HTTPException(status_code=404, detail="Chat not found.")
    doc = await store(request).get(session_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Chat not found.")
    return doc


def _valid_id(session_id: str) -> bool:
    return re.fullmatch(SESSION_ID_PATTERN, session_id) is not None


@router.get("")
async def list_sessions(request: Request) -> list[dict[str, Any]]:
    return [summary(doc) for doc in await store(request).list()]


@router.post("", status_code=201)
async def create_session(body: SessionCreate, request: Request) -> dict[str, Any]:
    client = watsonx(request)
    params = project_params(request)
    created = await client.request("POST", "wx", "/v1/prompt_sessions", params=params, json={"name": body.title})
    session_id = created.json()["id"]
    try:
        entry = await client.request(
            "POST",
            "wx",
            f"/v1/prompt_sessions/{session_id}/entries",
            params=params,
            json={
                "name": "chat",
                "created_at": int(time.time() * 1000),
                "prompt": {"model_id": body.model_id, "data": {}},
            },
        )
        doc = await store(request).create(session_id, entry.json()["id"], body.title, body.mode)
    except Exception:
        # Do not leave an unindexed session behind in watsonx.
        try:
            await client.request("DELETE", "wx", f"/v1/prompt_sessions/{session_id}", params=params)
        except WatsonxError:
            pass
        raise
    return summary(doc)


@router.patch("/{session_id}")
async def rename_session(session_id: str, body: SessionRename, request: Request) -> dict[str, Any]:
    doc = await require_session(request, session_id)
    await watsonx(request).request(
        "PATCH", "wx", f"/v1/prompt_sessions/{session_id}", params=project_params(request), json={"name": body.title}
    )
    await store(request).rename(session_id, body.title)
    return summary({**doc, "title": body.title, "updated_at": int(time.time() * 1000)})


@router.delete("/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request) -> Response:
    await require_session(request, session_id)
    try:
        await watsonx(request).request("DELETE", "wx", f"/v1/prompt_sessions/{session_id}", params=project_params(request))
    except WatsonxError as exc:
        if exc.status_code != 404:
            raise
    await store(request).delete(session_id)
    return Response(status_code=204)


@router.get("/{session_id}/messages")
async def get_messages(session_id: str, request: Request) -> list[dict[str, str]]:
    doc = await require_session(request, session_id)
    resp = await watsonx(request).request(
        "GET", "wx", f"/v1/prompt_sessions/{session_id}/entries/{doc['entry_id']}", params=project_params(request)
    )
    items = resp.json().get("prompt", {}).get("chat_items", [])
    return [
        {"role": "user" if item.get("type") == "question" else "assistant", "content": item.get("content", "")}
        for item in items
    ]


@router.post("/{session_id}/turns", status_code=201)
async def add_turn(session_id: str, body: TurnCreate, request: Request) -> dict[str, str]:
    doc = await require_session(request, session_id)
    now = int(time.time() * 1000)
    items = [
        {"type": "question", "content": body.question, "status": "ready", "timestamp": now, "token_count": body.prompt_tokens},
        {"type": "answer", "content": body.answer, "status": "ready", "timestamp": now, "token_count": body.completion_tokens},
    ]
    await watsonx(request).request(
        "POST",
        "wx",
        f"/v1/prompt_sessions/{session_id}/entries/{doc['entry_id']}/chat_items",
        params=project_params(request),
        json=items,
    )
    await store(request).touch(session_id)
    return {"status": "saved"}
