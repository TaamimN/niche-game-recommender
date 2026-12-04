"""FastAPI recommendation service (run: uvicorn backend.app:app --reload)."""

from __future__ import annotations

import logging
import os
import json
import re
from datetime import datetime
from functools import lru_cache
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .catalog import Game, catalog_path, get_catalog
from .addition_store import (
    AdditionStoreUnavailable,
    DuplicateAdditionRequest,
    create_request,
    is_configured as is_addition_store_configured,
    list_approved_requests,
)
from .ranking import rerank
from .recommender_adapter import (
    RecommenderUnavailable,
    get_similar_games,
    is_model_available,
    module_name,
)

logger = logging.getLogger(__name__)
app = FastAPI(title="Niche Game Recommender API", version="0.1.0")
origins = [origin.strip() for origin in os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://localhost:4173,"
    "http://127.0.0.1:5173,http://127.0.0.1:4173,http://127.0.0.1:4174",
).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steam_app_ids: list[int] = Field(min_length=1, max_length=5)
    niche_preference: float = Field(ge=0, le=1, allow_inf_nan=False)
    exclude_steam_app_ids: list[int] = Field(default_factory=list, max_length=1000)
    limit: int = Field(default=20, ge=1, le=20)

    @field_validator("steam_app_ids", "exclude_steam_app_ids")
    @classmethod
    def positive_unique_ids(cls, values: list[int]) -> list[int]:
        if any(value <= 0 for value in values):
            raise ValueError("Game IDs must be positive integers")
        if len(set(values)) != len(values):
            raise ValueError("Game IDs must not contain duplicates")
        return values


class GameSummary(BaseModel):
    steam_app_id: int
    name: str
    niche_score: float
    positive_ratio: float
    review_count: int
    tags: str


class Recommendation(GameSummary):
    similarity_score: float
    niche_match: float
    score: float


class RecommendationResponse(BaseModel):
    recommendations: list[Recommendation]
    count: int
    niche_preference: float


class GameDetails(BaseModel):
    steam_app_id: int
    description: str = ""
    developers: list[str] = Field(default_factory=list)
    publishers: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    release_date: str = ""


STEAM_STORE_URL = re.compile(
    r"^https://store\.steampowered\.com/app/(?P<app_id>[1-9]\d*)(?:/[^?#\s]*)?/?(?:\?[^#\s]*)?$",
    re.IGNORECASE,
)


class AdditionRequestCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=120)
    steam_url: str = Field(min_length=1, max_length=300)
    review_count: int = Field(ge=0, le=2_147_483_647)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Game title is required")
        return cleaned

    @field_validator("steam_url")
    @classmethod
    def canonical_steam_url(cls, value: str) -> str:
        match = STEAM_STORE_URL.fullmatch(value.strip())
        if not match:
            raise ValueError("Use a complete Steam store app URL")
        return f"https://store.steampowered.com/app/{match.group('app_id')}/"

    @property
    def steam_app_id(self) -> int:
        match = STEAM_STORE_URL.fullmatch(self.steam_url)
        assert match is not None
        return int(match.group("app_id"))


class AdditionRequestResponse(BaseModel):
    id: str
    title: str
    steam_url: str
    review_count: int
    status: Literal["pending", "approved"]
    submitted_at: datetime


@lru_cache(maxsize=512)
def fetch_steam_details(steam_app_id: int) -> GameDetails:
    url = f"https://store.steampowered.com/api/appdetails?appids={steam_app_id}&cc=us&l=en"
    request = Request(url, headers={"User-Agent": "Lodestone/0.1 game-metadata"})
    try:
        with urlopen(request, timeout=6) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Steam metadata is temporarily unavailable") from exc
    record = payload.get(str(steam_app_id), {})
    if not record.get("success") or not isinstance(record.get("data"), dict):
        raise HTTPException(status_code=404, detail="Steam metadata was not found")
    data = record["data"]
    return GameDetails(
        steam_app_id=steam_app_id,
        description=str(data.get("short_description") or "").strip(),
        developers=[str(value) for value in data.get("developers") or []][:10],
        publishers=[str(value) for value in data.get("publishers") or []][:10],
        genres=[str(item.get("description")) for item in data.get("genres") or [] if isinstance(item, dict) and item.get("description")][:12],
        release_date=str((data.get("release_date") or {}).get("date") or "").strip(),
    )


def catalog_or_503() -> dict[int, Game]:
    try:
        return get_catalog()
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning("Game catalog unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=f"Game catalog unavailable: {exc}") from exc


@app.get("/health")
def health() -> dict:
    try:
        catalog = get_catalog()
        catalog_ready = True
        game_count = len(catalog)
    except (FileNotFoundError, OSError, ValueError):
        catalog_ready = False
        game_count = 0
    model_ready = is_model_available()
    return {
        "status": "ready" if catalog_ready and model_ready else "degraded",
        "catalog_ready": catalog_ready,
        "model_ready": model_ready,
        "game_count": game_count,
        "catalog_path": str(catalog_path()),
        "recommender_module": module_name(),
        "addition_store_configured": is_addition_store_configured(),
    }


@app.get("/games", response_model=list[GameSummary])
def search_games(
    q: Annotated[str, Query(max_length=100)] = "",
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> list[GameSummary]:
    """Return matching games so the frontend can let users choose their IDs."""
    query = q.strip().casefold()
    seen_names: set[str] = set()
    results: list[GameSummary] = []
    for game in catalog_or_503().values():
        name = game.name.casefold()
        if query not in name or name in seen_names:
            continue
        seen_names.add(name)
        results.append(GameSummary(
            steam_app_id=game.steam_app_id, name=game.name, niche_score=game.niche_score,
            positive_ratio=game.positive_ratio, review_count=game.review_count, tags=game.tags,
        ))
        if len(results) >= limit:
            break
    return results


@app.get("/games/{steam_app_id}/details", response_model=GameDetails)
def game_details(steam_app_id: int) -> GameDetails:
    if steam_app_id not in catalog_or_503():
        raise HTTPException(status_code=404, detail="Game is not in the Lodestone catalog")
    return fetch_steam_details(steam_app_id)


@app.get("/addition-requests", response_model=list[AdditionRequestResponse])
def approved_addition_requests(
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> list[AdditionRequestResponse]:
    try:
        return [AdditionRequestResponse(**row) for row in list_approved_requests(limit)]
    except (AdditionStoreUnavailable, ValueError, TypeError) as exc:
        logger.warning("Game request storage unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Community suggestions are temporarily unavailable") from exc


@app.post("/addition-requests", response_model=AdditionRequestResponse, status_code=201)
def submit_addition_request(request: AdditionRequestCreate) -> AdditionRequestResponse:
    if request.steam_app_id in catalog_or_503():
        raise HTTPException(status_code=409, detail="This game is already in the Lodestone catalog")
    try:
        row = create_request({
            "steam_app_id": request.steam_app_id,
            "title": request.title,
            "steam_url": request.steam_url,
            "review_count": request.review_count,
            "status": "pending",
        })
        return AdditionRequestResponse(**row)
    except DuplicateAdditionRequest as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (AdditionStoreUnavailable, ValueError, TypeError) as exc:
        logger.warning("Could not submit game request: %s", exc)
        raise HTTPException(status_code=503, detail="Game requests are temporarily unavailable") from exc


@app.post("/recommendations", response_model=RecommendationResponse)
def recommendations(request: RecommendationRequest) -> RecommendationResponse:
    catalog = catalog_or_503()
    missing = sorted(set(request.steam_app_ids) - catalog.keys())
    if missing:
        raise HTTPException(status_code=422, detail={"unknown_steam_app_ids": missing})

    try:
        candidates = get_similar_games(request.steam_app_ids, top_k=200)
        niche_weight = float(os.getenv("NICHE_WEIGHT", "0.35"))
        ranked = rerank(
            catalog, candidates, request.steam_app_ids, request.exclude_steam_app_ids,
            request.niche_preference, niche_weight=niche_weight, limit=request.limit,
        )
    except RecommenderUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        logger.exception("Candidate model or configuration returned invalid data")
        raise HTTPException(status_code=502, detail=f"Invalid recommendation data: {exc}") from exc
    except Exception as exc:
        logger.exception("Candidate model failed")
        raise HTTPException(status_code=502, detail="Candidate model failed") from exc

    return RecommendationResponse(
        recommendations=[Recommendation(**game) for game in ranked],
        count=len(ranked), niche_preference=request.niche_preference,
    )
