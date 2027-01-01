import json
from collections.abc import AsyncIterator
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from app.watsonx import WatsonxClient, WatsonxError

router = APIRouter(prefix="/api")

MODEL_ID_PATTERN = r"^[A-Za-z0-9._/-]{1,100}$"
# Room for a question plus the text extracted from a PDF (see documents.MAX_TEXT_CHARS).
MAX_TEXT_LENGTH = 80_000
# Images arrive as base64 data URLs. Allowlisted types, about 4 MB of image data (base64 is 4/3 larger).
IMAGE_DATA_URL_PATTERN = r"^data:image/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$"
MAX_IMAGE_URL_LENGTH = 5_600_000
MAX_IMAGES_PER_REQUEST = 4


class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class ImageUrl(BaseModel):
    url: str = Field(pattern=IMAGE_DATA_URL_PATTERN, max_length=MAX_IMAGE_URL_LENGTH)


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrl


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)] | Annotated[list[ContentPart], Field(min_length=1, max_length=5)]

    @model_validator(mode="after")
    def only_user_sends_parts(self) -> "ChatMessage":
        if isinstance(self.content, list) and self.role != "user":
            raise ValueError("Only user messages can contain images.")
        return self


class ChatRequest(BaseModel):
    model_id: str = Field(pattern=MODEL_ID_PATTERN)
    messages: list[ChatMessage] = Field(min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)

    @model_validator(mode="after")
    def limit_images(self) -> "ChatRequest":
        count = sum(
            isinstance(part, ImagePart)
            for message in self.messages
            if isinstance(message.content, list)
            for part in message.content
        )
        if count > MAX_IMAGES_PER_REQUEST:
            raise ValueError("Too many images.")
        return self


def watsonx(request: Request) -> WatsonxClient:
    return request.app.state.watsonx


@router.get("/models")
async def list_models(request: Request) -> list[dict]:
    resp = await watsonx(request).request(
        "GET",
        "ml",
        "/ml/v1/foundation_model_specs",
        params={"filters": "function_text_chat", "limit": 200},
    )
    models = []
    for spec in resp.json().get("resources", []):
        functions = {f.get("id") for f in spec.get("functions", [])}
        models.append(
            {
                "model_id": spec["model_id"],
                "label": spec.get("label") or spec["model_id"],
                "provider": spec.get("provider"),
                "supports_images": "image_chat" in functions,
            }
        )
    return models


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    client = watsonx(request)
    payload: dict = {
        "model_id": body.model_id,
        "project_id": request.app.state.settings.watsonx_project_id,
        "messages": [m.model_dump() for m in body.messages],
    }
    if body.temperature is not None:
        payload["temperature"] = body.temperature
    if body.max_tokens is not None:
        payload["max_tokens"] = body.max_tokens

    lines = client.stream_lines("POST", "ml", "/ml/v1/text/chat_stream", json=payload)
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
