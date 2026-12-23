"""Point d'entrée de production : sert l'API et le dashboard React sur la même URL."""

from __future__ import annotations

from fastapi.staticfiles import StaticFiles
from starlette.responses import FileResponse
from starlette.routing import Route

from .config import PROJECT_ROOT
from .main import app

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


async def _dashboard(_request) -> FileResponse:
    return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})


app.router.routes.insert(0, Route("/", _dashboard, include_in_schema=False))
app.mount("/", StaticFiles(directory=FRONTEND_DIST), name="frontend")