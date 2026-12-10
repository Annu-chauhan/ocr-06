"""Request security for the local API.

* Host check (always on): the Host header must name an allowed host (PDFI_API_ALLOWED_HOSTS; port ignored).
  Blocks DNS-rebinding, where a web page re-points its own domain at 127.0.0.1.
* Origin check (always on): a browser request that changes state (POST/PUT/PATCH/DELETE) and carries an Origin
  header must come from an allowed host, so other web sites cannot trigger uploads. Requests without Origin
  (CLI, curl, tests) are not affected.
* Optional token (PDFI_API_AUTH_TOKEN): when set, every /api/ endpoint except /api/health and /api/auth/* needs
  `Authorization: Bearer <token>` or the HttpOnly cookie set by POST /api/auth/login. Compared in constant time.
  The token is never logged or returned.
"""

from __future__ import annotations

import hmac
from typing import Any
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse

from src.config.settings import Settings
from src.monitoring.audit import is_loopback

AUTH_COOKIE = "pdfi_session"
OPEN_API_PATHS = ("/api/health", "/api/auth/")
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _hostname(value: str) -> str:
    """Host header / Origin authority -> lower-case host without port or IPv6 brackets."""
    v = value.strip().lower()
    if v.startswith("["):
        return v[1:v.index("]")] if "]" in v else v.strip("[]")
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


def token_configured(settings: Settings) -> bool:
    return settings.api_auth_token is not None


def token_valid(settings: Settings, presented: str | None) -> bool:
    if settings.api_auth_token is None or not presented:
        return False
    return hmac.compare_digest(presented.encode(), settings.api_auth_token.get_secret_value().encode())


def presented_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(AUTH_COOKIE)


def check_request(settings: Settings, request: Request) -> JSONResponse | None:
    """None if the request may proceed, else the error response."""
    allowed = settings.allowed_hosts
    host = _hostname(request.headers.get("host", ""))
    if host not in allowed:
        return JSONResponse(status_code=400, content={"error": "invalid_host", "message": "Host not allowed"})
    origin = request.headers.get("origin")
    if request.method in UNSAFE_METHODS and origin and origin != "null":
        if _hostname(urlsplit(origin).netloc) not in allowed:
            return JSONResponse(status_code=403, content={"error": "invalid_origin",
                                                          "message": "Cross-origin request rejected"})
    elif request.method in UNSAFE_METHODS and origin == "null":
        return JSONResponse(status_code=403, content={"error": "invalid_origin", "message": "Cross-origin request rejected"})
    path = request.url.path
    if (token_configured(settings) and path.startswith("/api/") and not path.startswith(OPEN_API_PATHS)
            and not token_valid(settings, presented_token(request))):
        return JSONResponse(status_code=401, content={"error": "unauthorized", "message": "Access token required"})
    return None


def auth_status(settings: Settings, bind_host: str | None = None) -> dict[str, Any]:
    host = bind_host or settings.api_host
    return {
        "token_required": token_configured(settings),
        "bind_host": host,
        "bind_is_loopback": is_loopback(host),
        "host_check": sorted(settings.allowed_hosts),
        "origin_check": "state-changing browser requests must come from an allowed host",
        "authorization": ("single shared access token (no per-user roles)" if token_configured(settings)
                          else "none: access limited to this machine (loopback bind)"),
    }


def bind_allowed(settings: Settings, host: str) -> bool:
    """Without a token the server may only listen on a loopback address."""
    return token_configured(settings) or is_loopback(host)
