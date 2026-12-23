"""CosmeticVision AI - FastAPI application entry point."""

from __future__ import annotations
from .routers import chat
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import get_settings
from .database import init_db
from .errors import APIError
from .logging_config import setup_logging
from .routers import health, history, inspections, lime, xai
from .routers import settings as settings_router
from .schemas import RootResponse
from .services.job_manager import (
    get_job_manager,
    mark_interrupted_batches,
    shutdown_job_manager,
)
from .services.lime_service import (
    get_lime_job_manager,
    shutdown_lime_job_manager,
)

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)

# Machine-readable error codes for consistent error responses.
_HTTP_ERROR_CODES: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the database, recover stale batches and manage the worker."""
    logger.info(
        "Starting %s v%s (env=%s, gemini_mode=%s)",
        settings.app_name,
        settings.app_version,
        settings.app_env,
        settings.gemini_effective_mode,
    )
    init_db()
    if settings.gemini_effective_mode == "unconfigured":
        logger.warning(
            "GEMINI_MOCK_MODE is false but GEMINI_API_KEY is missing: "
            "live Gemini analysis is not available."
        )
    try:
        recovered = mark_interrupted_batches()
        if recovered:
            logger.warning(
                "%d batch(es) were interrupted by a previous shutdown and marked FAILED.",
                recovered,
            )
    except Exception:  # pragma: no cover - defensive startup path
        logger.exception("Could not recover interrupted batches")
    app.state.job_manager = get_job_manager()
    app.state.lime_job_manager = get_lime_job_manager()
    yield
    shutdown_lime_job_manager(wait=False)
    app.state.lime_job_manager = None
    shutdown_job_manager(wait=False)
    app.state.job_manager = None
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description="AI-powered industrial visual quality inspection platform for cosmetic bottles.",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None,
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Consistent error responses: {"error": {"code": ..., "message": ...}}
# ---------------------------------------------------------------------------
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = _HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": code, "message": message}},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Only expose location, message and type (never raw input values).
    details = [
        {"loc": [str(part) for part in err.get("loc", [])], "msg": err.get("msg", ""), "type": err.get("type", "")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed.",
                "details": details,
            }
        },
    )


@app.exception_handler(APIError)
async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "Internal server error."}},
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_model=RootResponse, include_in_schema=False)
def root() -> RootResponse:
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        docs="/docs",
        health="/api/health",
    )


app.include_router(health.router, prefix="/api")
app.include_router(inspections.router, prefix="/api")
app.include_router(xai.router, prefix="/api")
app.include_router(lime.router, prefix="/api")
app.include_router(history.router, prefix="/api")
app.include_router(settings_router.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
