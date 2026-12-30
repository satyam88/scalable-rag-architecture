"""Stateless query API. Scale it horizontally behind a load balancer."""
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from rag import config, models, pipeline, state, store
from rag.generate import GenerationError

slots = threading.BoundedSemaphore(config.MAX_INFLIGHT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    models.warm_up()  # pay the model load before the readiness probe passes
    app.state.redis, app.state.qdrant = state.connect(), store.client()
    yield


app = FastAPI(title="Scalable RAG", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


def caller(x_api_key: Annotated[str, Header()]) -> tuple[str, tuple[str, ...]]:
    """Tenant and roles come from the credential, never from the request body."""
    identity = config.API_KEYS.get(x_api_key)
    if not identity:
        raise HTTPException(401, "invalid API key")
    return identity


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """The page holds no data. It calls /query with a key, like any other client."""
    return FileResponse(Path(__file__).with_name("ui.html"))


@app.post("/query")
def query(body: Query, who: Annotated[tuple, Depends(caller)]) -> dict:
    # Reject early rather than queue without limit and time out for everybody.
    if not slots.acquire(blocking=False):
        raise HTTPException(503, "overloaded, retry shortly", headers={"Retry-After": "1"})
    try:
        return pipeline.answer(app.state.redis, app.state.qdrant, *who, body.question)
    except GenerationError as error:
        raise HTTPException(502, str(error)) from error
    finally:
        slots.release()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    try:
        app.state.redis.ping()
        target = store.current_target(app.state.qdrant)
    except Exception as error:
        raise HTTPException(503, "a dependency is unavailable") from error
    if not target:
        raise HTTPException(503, "no live index yet: run rag.setup")
    return {"status": "ready", "collection": target}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
