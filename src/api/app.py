"""FastAPI upload + processing interface. Every value returned comes from the pipeline's own
outputs (registry, metadata, structured/unstructured/review files); nothing is synthesised here."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api import security
from src.api.jobs import JobManager, PipelineFactory
from src import __version__
from src.api.benchmark import build_benchmark_router
from src.api.kpis import build_kpi_router
from src.api.privacy import build_privacy_router
from src.api.quality import build_quality_router
from src.api.realworld import build_realworld_router
from src.api.review import build_review_router
from src.api.uploads import UploadError, is_valid_document_id, store_upload, stored_pdf, upload_dir_for
from src.config.settings import Settings, get_settings
from src.ingestion import DocumentRegistry
from src.ingestion.registry import owner_is_gone
from src.monitoring.audit import AuditLog, get_network_monitor
from src.monitoring.logger import setup_logging
from src.pipeline import Pipeline

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
MULTIPART_OVERHEAD = 64 * 1024

# download format -> (folder property, filename pattern, media type)
DOWNLOADS: dict[str, tuple[str, str, str]] = {
    "json": ("structured_dir", "{id}.json", "application/json"),
    "csv": ("structured_dir", "{id}.csv", "text/csv"),
    "xlsx": ("structured_dir", "{id}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "md": ("unstructured_dir", "{id}.md", "text/markdown"),
    "txt": ("unstructured_dir", "{id}.txt", "text/plain"),
    "text-json": ("unstructured_dir", "{id}.json", "application/json"),
    "review": ("review_dir", "{id}_review.json", "application/json"),
    "normalized": ("metadata_dir", "{id}_normalized.json", "application/json"),
    "report": ("reports_dir", "{id}_report.json", "application/json"),
    "report-txt": ("reports_dir", "{id}_report.txt", "text/plain"),
}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read %s: %s", path, exc)
        return None


def create_app(settings: Settings | None = None, pipeline_factory: PipelineFactory | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_dirs()
    setup_logging(settings.logs_dir, settings.log_level)
    registry = DocumentRegistry(settings.metadata_dir, settings.failed_dir)
    get_network_monitor().install()  # in-process outbound-connection monitor (host/port only)
    audit = AuditLog(settings.logs_dir, settings.audit_log_enabled)
    owner = f"api:{os.getpid()}"
    # Startup recovery: a document left in "processing" is marked interrupted only if its owner process
    # (API server or CLI run) is no longer running, or no owner was recorded. Live owners are left alone.
    registry.mark_interrupted(owner_is_gone)
    jobs = JobManager(pipeline_factory or (lambda reprocess: Pipeline(settings, overwrite=reprocess, owner=owner)),
                      workers=settings.api_workers)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.shutdown()

    app = FastAPI(title="PDF Document Intelligence", version=__version__, lifespan=lifespan)
    app.state.settings, app.state.jobs, app.state.audit, app.state.registry = settings, jobs, audit, registry
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(build_review_router(settings, audit))
    app.include_router(build_kpi_router(settings, registry))
    app.include_router(build_benchmark_router(settings, registry, audit))
    app.include_router(build_privacy_router(settings, registry, audit, get_network_monitor()))
    app.include_router(build_quality_router(settings, registry))  # S7: read-only evaluation dashboard
    app.include_router(build_realworld_router(settings, registry, audit))  # real-world human-verified evaluation

    def _uploaded_or_404(document_id: str) -> None:
        if not is_valid_document_id(document_id) or not upload_dir_for(settings, document_id).is_dir():
            raise HTTPException(status_code=404, detail="Unknown document")

    @app.exception_handler(UploadError)
    async def _upload_error(_: Request, exc: UploadError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.code, "message": exc.message})

    @app.middleware("http")
    async def _security(request: Request, call_next):  # host / origin / optional token, before anything else
        denied = security.check_request(settings, request)
        if denied is not None:
            audit.record("request_denied", reason=denied.status_code, method=request.method,
                         path=request.url.path)
            return denied
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        else:  # page + static assets: always revalidate (ETag -> cheap 304), never run a stale cached script
            response.headers.setdefault("Cache-Control", "no-cache")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.post("/api/auth/login")
    async def login(response: Response, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if not security.token_configured(settings):
            return {"token_required": False}
        if not security.token_valid(settings, str(payload.get("token") or "")):
            audit.record("login_failed")
            raise HTTPException(status_code=401, detail="Invalid access token")
        response.set_cookie(security.AUTH_COOKIE, settings.api_auth_token.get_secret_value(), httponly=True,
                            samesite="strict", secure=False, path="/")
        audit.record("login")
        return {"token_required": True, "authenticated": True}

    @app.post("/api/auth/logout")
    async def logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(security.AUTH_COOKIE, path="/")
        return {"authenticated": False}

    @app.get("/api/auth/status")
    async def auth_state(request: Request) -> dict[str, Any]:
        required = security.token_configured(settings)
        ok = (not required) or security.token_valid(settings, security.presented_token(request))
        return {"token_required": required, "authenticated": ok}

    @app.middleware("http")
    async def _reject_oversized(request: Request, call_next):  # reject before the body is read
        if request.method == "POST" and request.url.path == "/api/documents":
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > settings.max_file_size_bytes + MULTIPART_OVERHEAD:
                return JSONResponse(status_code=413, content={
                    "error": "file_too_large", "message": f"File exceeds the {settings.max_file_size_mb:g} MB limit"})
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:  # sync: blocking HTTP/Redis checks run in the threadpool
        from src.cache import ClassificationCache
        from src.classification.llm import make_backend

        tesseract = settings.resolve_tesseract_cmd()
        ollama: dict[str, Any] = {"configured_model": settings.llm_model, "reachable": False, "model_available": False}
        backend = make_backend(settings)
        if backend is not None:
            ollama["reachable"] = backend.is_available()
            if ollama["reachable"]:
                ollama["model_id"] = backend.model_id
                ollama["model_available"] = not backend.model_id.endswith("@unknown")
        redis_ok = settings.cache_enabled and ClassificationCache.from_settings(settings).ping()
        return {
            "tesseract": {"available": bool(tesseract and Path(tesseract).exists()), "path": tesseract},
            "ollama": ollama,
            "redis": {"enabled": settings.cache_enabled, "reachable": bool(redis_ok)},
            "limits": {"max_file_size_mb": settings.max_file_size_mb, "accepted": [".pdf"]},
        }

    @app.post("/api/documents", status_code=202)
    async def upload(file: UploadFile = File(...), reprocess: bool = Form(False)) -> dict[str, Any]:
        stored = await store_upload(file, settings, registry)
        job = jobs.submit(stored.document_id, stored.filename, stored.path, reprocess)
        audit.record("upload", document_id=stored.document_id, size_bytes=stored.size_bytes,
                     pages=stored.page_count, reprocess=reprocess, job_id=job.job_id)
        return {
            "job_id": job.job_id,
            "document_id": stored.document_id,
            "filename": stored.filename,
            "size_bytes": stored.size_bytes,
            "page_count": stored.page_count,
            "status_url": f"/api/jobs/{job.job_id}",
            "document_url": f"/api/documents/{stored.document_id}",
        }

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job")
        return job.model_dump(mode="json")

    @app.get("/api/documents")
    async def list_documents() -> list[dict[str, Any]]:
        """Only documents uploaded through the API (never CLI samples)."""
        out = []
        for d in settings.uploads_dir.iterdir():
            if d.is_dir() and is_valid_document_id(d.name):
                meta = registry.get(d.name)
                pdf = stored_pdf(settings, d.name)
                out.append({
                    "document_id": d.name,
                    "filename": meta.filename if meta else (pdf.name if pdf else None),
                    "status": meta.status.value if meta else "unknown",
                    "page_count": meta.page_count if meta else None,
                    "updated_at": meta.updated_at.isoformat() if meta else None,
                })
        return sorted(out, key=lambda x: x["updated_at"] or "", reverse=True)

    @app.get("/api/documents/{document_id}")
    async def document_results(document_id: str) -> dict[str, Any]:
        _uploaded_or_404(document_id)
        meta = registry.get(document_id)
        md = settings.metadata_dir
        downloads = {
            fmt: f"/api/documents/{document_id}/download/{fmt}"
            for fmt, (folder, pattern, _) in DOWNLOADS.items()
            if (getattr(settings, folder) / pattern.format(id=document_id)).exists()
        }
        report = _read_json(settings.reports_dir / f"{document_id}_report.json") or {}
        audit.record("document_viewed", document_id=document_id)
        return {
            "document_id": document_id,
            "metadata": meta.model_dump(mode="json", exclude={"source_path"}) if meta else None,
            "stages": report.get("stages"),  # stage trace of the latest run (completed / failed / not_executed)
            "pages": _read_json(md / f"{document_id}_pages.json"),
            "metrics": _read_json(md / f"{document_id}_metrics.json"),
            "validation": _read_json(md / f"{document_id}_validation.json"),
            "classification": _read_json(md / f"{document_id}_classification.json"),
            "structured": _read_json(settings.structured_dir / f"{document_id}.json"),
            "unstructured": _read_json(settings.unstructured_dir / f"{document_id}.json"),
            "review": _read_json(settings.review_dir / f"{document_id}_review.json"),
            "downloads": downloads,
        }

    @app.get("/api/documents/{document_id}/download/{fmt}")
    async def download(document_id: str, fmt: str) -> FileResponse:
        _uploaded_or_404(document_id)
        if fmt not in DOWNLOADS:
            raise HTTPException(status_code=404, detail="Unknown format")
        folder, pattern, media = DOWNLOADS[fmt]
        name = pattern.format(id=document_id)
        path = getattr(settings, folder) / name
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"No {fmt} output for this document")
        audit.record("download", document_id=document_id, format=fmt)
        return FileResponse(path, media_type=media, filename=name)

    return app
