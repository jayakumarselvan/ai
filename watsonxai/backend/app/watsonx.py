import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx

from app.config import Settings

logger = logging.getLogger("watsonx")

# ml: inference, wx: prompts and prompt sessions, dp: data platform (spaces and connections).
Base = Literal["ml", "wx", "dp"]
TOKEN_REFRESH_MARGIN_SECONDS = 60


class WatsonxError(Exception):
    """Upstream watsonx.ai or IAM failure. Details are logged, not exposed."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"watsonx upstream error {status_code}")
        self.status_code = status_code


class WatsonxClient:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(settings.request_timeout_seconds))
        self._token: str | None = None
        self._token_expires_at = 0.0
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def get_token(self) -> str:
        async with self._lock:
            if self._token and time.time() < self._token_expires_at - TOKEN_REFRESH_MARGIN_SECONDS:
                return self._token
            try:
                resp = await self._http.post(
                    self._settings.iam_url,
                    data={
                        "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                        "apikey": self._settings.watsonx_api_key.get_secret_value(),
                    },
                    headers={"Accept": "application/json"},
                )
            except httpx.HTTPError as exc:
                logger.error("IAM request failed error=%s", type(exc).__name__)
                raise WatsonxError(502) from exc
            if resp.status_code != 200:
                logger.error("IAM token request rejected status=%s", resp.status_code)
                raise WatsonxError(502)
            body = resp.json()
            self._token = body["access_token"]
            self._token_expires_at = time.time() + float(body.get("expires_in", 0))
            return self._token

    def _url(self, base: Base, path: str) -> str:
        wx_url = self._settings.watsonx_wx_url.rstrip("/")
        root = {"ml": self._settings.watsonx_url, "wx": wx_url, "dp": wx_url.removesuffix("/wx")}[base]
        return f"{root.rstrip('/')}/{path.lstrip('/')}"

    def _params(self, base: Base, params: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = dict(params or {})
        if base == "ml":
            merged.setdefault("version", self._settings.watsonx_api_version)
        return merged

    async def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {await self.get_token()}", "Accept": "application/json"}
        headers.update(extra or {})
        return headers

    async def request(
        self,
        method: str,
        base: Base,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> httpx.Response:
        try:
            resp = await self._http.request(
                method,
                self._url(base, path),
                params=self._params(base, params),
                json=json,
                headers=await self._headers(),
            )
        except httpx.HTTPError as exc:
            logger.error("watsonx request failed path=%s error=%s", path, type(exc).__name__)
            raise WatsonxError(502) from exc
        if resp.status_code >= 400:
            logger.error("watsonx returned an error path=%s status=%s", path, resp.status_code)
            raise WatsonxError(resp.status_code)
        return resp

    async def stream_lines(
        self,
        method: str,
        base: Base,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> AsyncIterator[str]:
        """Yield the raw lines of a server-sent event stream as they arrive."""
        headers = await self._headers({"Accept": "text/event-stream"})
        try:
            async with self._http.stream(
                method,
                self._url(base, path),
                params=self._params(base, params),
                json=json,
                headers=headers,
            ) as resp:
                if resp.status_code >= 400:
                    logger.error("watsonx stream rejected path=%s status=%s", path, resp.status_code)
                    raise WatsonxError(resp.status_code)
                async for line in resp.aiter_lines():
                    yield line
        except httpx.HTTPError as exc:
            logger.error("watsonx stream failed path=%s error=%s", path, type(exc).__name__)
            raise WatsonxError(502) from exc
