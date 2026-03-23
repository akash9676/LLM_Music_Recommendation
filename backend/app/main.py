"""FastAPI entrypoint."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.config import get_settings
from app.routes import auth_routes, data_routes, model_routes, playback_routes, recommend_routes

settings = get_settings()

app = FastAPI(title="Spotify SASRec + LoRA", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(SessionMiddleware, secret_key=settings.secret_key, same_site="lax")

app.include_router(auth_routes.router)
app.include_router(data_routes.router)
app.include_router(recommend_routes.router)
app.include_router(playback_routes.router)
app.include_router(model_routes.router)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


@app.get("/")
def serve_index() -> FileResponse:
    index = FRONTEND_DIR / "index.html"
    if not index.is_file():
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse("Frontend not found. Add frontend/index.html", status_code=404)
    return FileResponse(index)


if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
