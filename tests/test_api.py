from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as api
from backend.catalog import _read_catalog
from backend.recommender_adapter import RecommenderUnavailable

FIXTURE = Path(__file__).parent / "fixtures" / "games.csv"


@pytest.fixture(autouse=True)
def configured_catalog(monkeypatch):
    monkeypatch.setenv("GAMES_CSV", str(FIXTURE))
    monkeypatch.delenv("NICHE_WEIGHT", raising=False)
    _read_catalog.cache_clear()
    yield
    _read_catalog.cache_clear()


client = TestClient(api.app)


def test_game_search_deduplicates_titles():
    response = client.get("/games?q=hidden")
    assert response.status_code == 200
    assert [game["steam_app_id"] for game in response.json()] == [2]
    assert response.json()[0]["review_count"] == 20


def test_game_details_uses_validated_catalog_id(monkeypatch):
    expected = api.GameDetails(
        steam_app_id=1, description="A test game.", developers=["Small Studio"],
        publishers=["Tiny Publisher"], genres=["Indie"], release_date="Jan 1, 2024",
    )
    monkeypatch.setattr(api, "fetch_steam_details", lambda steam_app_id: expected)
    response = client.get("/games/1/details")
    assert response.status_code == 200
    assert response.json()["developers"] == ["Small Studio"]
    assert client.get("/games/999/details").status_code == 404


def test_recommendations_choose_niche_match_when_similarity_equal(monkeypatch):
    def stub(steam_app_ids, top_k):
        assert steam_app_ids == [1]
        assert top_k == 200
        return [
            {"steam_app_id": 3, "similarity_score": 0.8},
            {"steam_app_id": 2, "similarity_score": 0.8},
        ]
    monkeypatch.setattr(api, "get_similar_games", stub)
    response = client.post("/recommendations", json={
        "steam_app_ids": [1], "niche_preference": 0.9, "limit": 2,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert [game["steam_app_id"] for game in body["recommendations"]] == [2, 3]
    assert body["recommendations"][0]["score"] > body["recommendations"][1]["score"]


def test_excludes_seeds_previous_ids_and_same_name(monkeypatch):
    monkeypatch.setattr(api, "get_similar_games", lambda *_args, **_kw: [
        {"steam_app_id": 8, "similarity_score": 1.0}, # same title as seed id 1
        {"steam_app_id": 2, "similarity_score": 0.99},
        {"steam_app_id": 5, "similarity_score": 0.95}, # same title as 2
        {"steam_app_id": 3, "similarity_score": 0.9},
        {"steam_app_id": 6, "similarity_score": 0.8},
    ])
    response = client.post("/recommendations", json={
        "steam_app_ids": [1], "niche_preference": 0.5, "exclude_steam_app_ids": [2],
    })
    assert response.status_code == 200
    assert {r["steam_app_id"] for r in response.json()["recommendations"]} == {3, 6}


def test_invalid_input_is_rejected():
    for body in [
        {"steam_app_ids": [], "niche_preference": 0.5},
        {"steam_app_ids": [1, 1], "niche_preference": 0.5},
        {"steam_app_ids": [1], "niche_preference": 3},
        {"steam_app_ids": [999], "niche_preference": 0.3},
    ]:
        assert client.post("/recommendations", json=body).status_code == 422


def test_missing_model_returns_503(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise RecommenderUnavailable("Xavier's module not merged yet")
    monkeypatch.setattr(api, "get_similar_games", unavailable)
    response = client.post("/recommendations", json={
        "steam_app_ids": [1], "niche_preference": 0.5,
    })
    assert response.status_code == 503


def test_opt_in_demo_model(monkeypatch):
    monkeypatch.setenv("RECOMMENDER_MODULE", "backend.demo_recommender")
    # Uses actual adapter, not monkeypatched, so this is a full smoke test.
    response = client.post("/recommendations", json={
        "steam_app_ids": [1], "niche_preference": 0.8, "limit": 3,
    })
    assert response.status_code == 200, response.text
    assert 1 <= response.json()["count"] <= 3
    assert all(r["steam_app_id"] != 1 for r in response.json()["recommendations"])


def test_catalog_missing_is_503(monkeypatch, tmp_path):
    monkeypatch.setenv("GAMES_CSV", str(tmp_path / "missing.csv"))
    response = client.get("/games")
    assert response.status_code == 503
    assert client.get("/health").json()["catalog_ready"] is False
