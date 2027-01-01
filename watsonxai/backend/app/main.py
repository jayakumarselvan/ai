import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import get_settings
from app.cos import SpaceStorage, StorageError
from app.documents import router as documents_router
from app.history import HistoryStore
from app.history_routes import router as history_router
from app.kb import router as kb_router
from app.routes import router
from app.watsonx import WatsonxClient, WatsonxError

logger = logging.getLogger("app")
logging.basicConfig(level=logging.INFO, format="time=%(asctime)s level=%(levelname)s logger=%(name)s %(message)s")

GENERIC_ERRORS = {
    400: "The request was rejected by watsonx.ai.",
    404: "The requested watsonx.ai resource was not found.",
    429: "watsonx.ai is busy. Try again shortly.",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.watsonx = WatsonxClient(settings)
    app.state.storage = SpaceStorage(app.state.watsonx, settings.watsonx_space_id, settings.iam_url, settings.cos_bucket)
    app.state.history = HistoryStore(settings.mongodb_uri, settings.mongodb_db)
    try:
        await app.state.history.ensure_indexes()
    except PyMongoError as exc:
        logger.warning("MongoDB is not reachable at startup error=%s", type(exc).__name__)
    yield
    await app.state.watsonx.aclose()
    await app.state.history.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="watsonx chatbot middleware", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin],
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(WatsonxError)
    async def watsonx_error_handler(_: Request, exc: WatsonxError) -> JSONResponse:
        if exc.status_code in GENERIC_ERRORS:
            status, message = exc.status_code, GENERIC_ERRORS[exc.status_code]
        else:
            status, message = 502, "watsonx.ai is unavailable."
        return JSONResponse({"error": message}, status_code=status)

    @app.exception_handler(StorageError)
    async def storage_error_handler(_: Request, exc: StorageError) -> JSONResponse:
        return JSONResponse({"error": "File storage is unavailable."}, status_code=502)

    @app.exception_handler(PyMongoError)
    async def mongo_error_handler(_: Request, exc: PyMongoError) -> JSONResponse:
        logger.error("MongoDB error error=%s", type(exc).__name__)
        return JSONResponse({"error": "History storage is unavailable."}, status_code=503)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/watsonx")
    async def health_watsonx(request: Request) -> dict[str, str]:
        await request.app.state.watsonx.get_token()
        return {"status": "ok"}

    app.include_router(router)
    app.include_router(history_router)
    app.include_router(documents_router)
    app.include_router(kb_router)
    return app


app = create_app()
