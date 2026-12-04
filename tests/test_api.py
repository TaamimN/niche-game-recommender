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


def test_submit_addition_request_is_canonicalized_and_pending(monkeypatch):
    stored = {
        "id": "15e414c1-284d-41f2-886a-981e8022a4ca",
        "title": "Small Game",
        "steam_url": "https://store.steampowered.com/app/999/",
        "review_count": 42,
        "status": "pending",
        "submitted_at": "2026-12-03T12:00:00Z",
    }
    def insert(payload):
        assert payload == {
            "steam_app_id": 999,
            "title": "Small Game",
            "steam_url": "https://store.steampowered.com/app/999/",
            "review_count": 42,
            "status": "pending",
        }
        return stored
    monkeypatch.setattr(api, "create_request", insert)
    response = client.post("/addition-requests", json={
        "title": "  Small   Game ",
        "steam_url": "https://store.steampowered.com/app/999/small_game/?utm_source=test",
        "review_count": 42,
    })
    assert response.status_code == 201, response.text
    assert response.json()["status"] == "pending"
    assert response.json()["steam_url"] == "https://store.steampowered.com/app/999/"


def test_addition_request_rejects_existing_or_invalid_games(monkeypatch):
    monkeypatch.setattr(api, "create_request", lambda _payload: pytest.fail("must not insert"))
    existing = client.post("/addition-requests", json={
        "title": "Favorite Hero", "steam_url": "https://store.steampowered.com/app/1/", "review_count": 100,
    })
    invalid = client.post("/addition-requests", json={
        "title": "Not Steam", "steam_url": "https://example.com/app/999/", "review_count": 1,
    })
    assert existing.status_code == 409
    assert invalid.status_code == 422


def test_only_approved_addition_requests_are_returned(monkeypatch):
    monkeypatch.setattr(api, "list_approved_requests", lambda limit: [{
        "id": "02d42bbf-137c-4c7b-b316-628e671159ef",
        "title": "Approved Game",
        "steam_url": "https://store.steampowered.com/app/999/",
        "review_count": 12,
        "status": "approved",
        "submitted_at": "2026-12-03T12:00:00Z",
    }] if limit == 20 else [])
    response = client.get("/addition-requests")
    assert response.status_code == 200
    assert response.json()[0]["title"] == "Approved Game"
