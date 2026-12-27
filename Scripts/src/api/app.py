"""Assembly and lifecycle only. Endpoints live in routers/."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import deps
from .routers import dataset, health, inference


@asynccontextmanager
async def lifespan(app: FastAPI):
    # An already-injected pipeline wins, so a test's fixture is not replaced by
    # a second weight load.
    if deps.peek_pipeline() is None:
        deps.get_pipeline()
    yield
    deps.set_pipeline(None)


def create_app() -> FastAPI:
    app = FastAPI(
        title="SubspaceAD OK/NG inspection API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router, tags=["health"])
    app.include_router(dataset.router, tags=["dataset"])
    app.include_router(inference.router, tags=["model"])
    return app


app = create_app()
