from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Any, Literal, Optional, Union

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from engine import (
    EngineBadRequestError,
    EngineConflictError,
    EngineNotFoundError,
    RecommendationEngine,
)
from evaluate import run_evaluation

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

_state_lock = threading.RLock()
engine: Optional[RecommendationEngine] = None
metrics_cache: Optional[dict] = None


def _ensure_initialized() -> tuple[RecommendationEngine, dict]:
    """Initialize engine and evaluation metrics cache once (thread-safe)."""
    global engine, metrics_cache
    with _state_lock:
        if engine is None:
            engine = RecommendationEngine()
        if metrics_cache is None:
            metrics_cache = run_evaluation(tune_weights=True)
            chosen = metrics_cache.get("chosen_weights")
            if isinstance(chosen, dict) and hasattr(engine, "set_weights"):
                engine.set_weights(chosen)
        return engine, metrics_cache


def get_engine() -> RecommendationEngine:
    eng, _ = _ensure_initialized()
    return eng


def get_metrics_cache() -> dict:
    _, cache = _ensure_initialized()
    return cache


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_initialized()
    yield


app = FastAPI(
    title="Smart Content Discovery Engine",
    description="Personalised 'For You' recommendation engine API (NEXATHON 2026)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Exception Handlers ---


@app.exception_handler(EngineNotFoundError)
async def not_found_handler(_: Request, exc: EngineNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(EngineConflictError)
async def conflict_handler(_: Request, exc: EngineConflictError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(EngineBadRequestError)
async def bad_request_handler(_: Request, exc: EngineBadRequestError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def internal_error_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal error"})


# --- Request Schemas ---


class InteractRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=64)
    post_id: str = Field(..., min_length=1, max_length=64)
    action: Literal["like", "skip", "view", "share", "save"]
    dwell_seconds: Optional[float] = Field(None, ge=0, le=600)


class CreateUserRequest(BaseModel):
    user_id: Optional[str] = Field(None, max_length=64)
    name: Optional[str] = Field(None, max_length=60)
    # Any shape: {"cricket": 0.9}, ["cricket", "ai"], "cricket, ai", [{"tag": "ai", "weight": 0.5}]
    interests: Optional[Any] = None


class InterestsRequest(BaseModel):
    interests: Any
    replace: bool = False


class TrendingRequest(BaseModel):
    tags: list[str]


class CreatePostRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    tags: Union[list[str], str]
    author: Optional[str] = Field(None, max_length=50)


class SimulateRequest(BaseModel):
    events: int = Field(40, ge=0, le=500)
    new_posts: int = Field(2, ge=0, le=20)
    seed: Optional[int] = None


class BulkPostsRequest(BaseModel):
    posts: list[dict] = Field(..., min_length=1, max_length=1000)


# --- Endpoints ---


@app.get("/", include_in_schema=False)
def serve_dashboard():
    if not INDEX_HTML.is_file():
        return JSONResponse(
            status_code=404,
            content={"detail": "Dashboard static/index.html not found"},
        )
    return FileResponse(
        INDEX_HTML,
        media_type="text/html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.get("/health")
def health() -> dict:
    return get_engine().get_health()


@app.get("/feed/{user_id}")
def get_feed(
    user_id: str,
    limit: int = Query(10, ge=1, le=1000),
    interests: Optional[str] = Query(None, max_length=500, description="Optional, e.g. cricket,ai"),
) -> dict:
    """Feed for ANY user id. An id never seen before becomes a new cold-start user."""
    return get_engine().get_feed(user_id=user_id, limit=limit, interests=interests)


@app.get("/feed")
def get_feed_by_query(
    user_id: str = Query(..., min_length=1, max_length=64),
    limit: int = Query(10, ge=1, le=1000),
    interests: Optional[str] = Query(None, max_length=500),
) -> dict:
    """Same as /feed/{user_id}, for clients that send the id as a query parameter."""
    return get_engine().get_feed(user_id=user_id, limit=limit, interests=interests)


@app.post("/interact")
def interact(payload: InteractRequest) -> dict:
    return get_engine().interact(
        user_id=payload.user_id,
        post_id=payload.post_id,
        action=payload.action,
        dwell_seconds=payload.dwell_seconds,
    )


@app.get("/users")
def list_users() -> list[dict]:
    eng = get_engine()
    if hasattr(eng, "list_users"):
        return eng.list_users()
    return [
        {
            "id": user["id"],
            "name": user.get("name", user["id"]),
            "interests": dict(user.get("interests", {})),
        }
        for user in eng.users.values()
    ]


@app.post("/users", status_code=201)
def create_user(payload: CreateUserRequest) -> dict:
    return get_engine().create_user(
        user_id=payload.user_id,
        name=payload.name,
        interests=payload.interests,
    )


@app.get("/users/{user_id}")
def get_user(user_id: str) -> dict:
    return get_engine().get_user(user_id)


@app.put("/users/{user_id}/interests")
def update_interests(user_id: str, payload: InterestsRequest) -> dict:
    """Add interests (or replace them with replace=true). Creates the user if needed."""
    return get_engine().update_interests(user_id, payload.interests, replace=payload.replace)


@app.get("/topics")
def list_topics() -> dict:
    """Topics and tags the catalogue knows, for onboarding screens."""
    eng = get_engine()
    with eng._lock:
        topics = sorted({p["tags"][0] for p in eng.posts})
        tags = sorted({t for p in eng.posts for t in p["tags"]})
    return {"topics": topics, "tags": tags}


@app.get("/users/{user_id}/insights")
def get_user_insights(user_id: str) -> dict:
    return get_engine().get_insights(user_id)


@app.get("/trending")
def get_trending() -> dict:
    """Trending is computed automatically from the last 30 minutes of likes, shares, saves and views."""
    eng = get_engine()
    with eng._lock:
        return {"trending": eng.active_trending(), "scores": eng.trending_scores(), "manual_override": list(eng.trending_tags)}


@app.post("/simulate")
def simulate(payload: SimulateRequest = SimulateRequest()) -> dict:
    """Random users scroll, like, share and save; random new posts appear. Trending emerges on its own."""
    return get_engine().simulate(events=payload.events, new_posts=payload.new_posts, seed=payload.seed)


@app.post("/trending", include_in_schema=False)
def set_trending(payload: TrendingRequest) -> dict:
    return get_engine().set_trending(payload.tags)


@app.get("/metrics")
def get_metrics() -> dict:
    return get_metrics_cache()


@app.get("/posts")
def list_posts(
    tag: Optional[str] = None,
    limit: int = Query(50, ge=1, le=5000),
) -> list[dict]:
    return get_engine().list_posts(tag=tag, limit=limit)


@app.post("/posts/bulk", status_code=201)
def create_posts_bulk(payload: BulkPostsRequest) -> dict:
    return get_engine().create_posts(payload.posts)


@app.post("/posts", status_code=201)
def create_post(payload: CreatePostRequest) -> dict:
    return get_engine().create_post(
        title=payload.title,
        tags=payload.tags,
        author=payload.author,
    )


@app.post("/reset")
def reset() -> dict:
    eng = get_engine()
    result = eng.reset()
    cache = get_metrics_cache()
    chosen = cache.get("chosen_weights")
    if isinstance(chosen, dict) and hasattr(eng, "set_weights"):
        eng.set_weights(chosen)
    return result


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
