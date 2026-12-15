import os

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.openapi import SESSION_COOKIE
from app.services.errors import UserError

SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
BASE_CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'"
CSP = f"{BASE_CSP}; frame-ancestors 'none'"
DOCS_CSP = f"{BASE_CSP}; frame-ancestors 'self'; img-src 'self' data:; font-src 'self' data:"
DOCS_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/favicon.svg?v=2" type="image/svg+xml">
<title>EEG harmful brain activity API</title>
</head>
<body>
<div id="docs"></div>
<script src="/scalar/standalone.js"></script>
<script src="/scalar/init.js?v=12"></script>
</body>
</html>
"""

router = APIRouter()


async def browser_writes_need_the_viewer_origin(request: Request, call_next):
    from_browser = SESSION_COOKIE in request.cookies or request.url.path == "/v1/session"
    if request.method not in SAFE_METHODS and from_browser and request.headers.get("origin") != config.PUBLIC_ORIGIN:
        return JSONResponse({"detail": "requests must come from the viewer"}, 403)
    return await call_next(request)


async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = DOCS_CSP if request.url.path == "/docs" else CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith("/assets/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


def user_error(request: Request, error: UserError) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, error.status_code, headers=error.headers)


@router.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True}


@router.get("/docs", include_in_schema=False, response_class=HTMLResponse)
def api_reference() -> str:
    return DOCS_PAGE


def serve_viewer(app: FastAPI) -> None:
    app.mount(
        "/",
        StaticFiles(directory=os.environ.get("WEB_DIR", "web/dist"), html=True, check_dir=False),
        name="web",
    )
