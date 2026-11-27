import pytest

from backend.catalog import Game
from backend.ranking import rerank


@pytest.fixture
def catalog():
    return {
        1: Game(1, "Seed", "", 0.5, 0.7, 100, ""),
        2: Game(2, "Obscure", "", 0.9, 0.5, 10, ""),
        3: Game(3, "Common", "", 0.1, 0.9, 1000, ""),
        4: Game(4, "Obscure", "", 0.9, 0.5, 10, ""),
    }


def test_prefers_similarity_when_niche_weight_zero(catalog):
    results = rerank(catalog, [(2, 0.5), (3, 0.9)], [1], [], 1.0, niche_weight=0)
    assert [row["steam_app_id"] for row in results] == [3, 2]


def test_prefers_niche_when_niche_weight_one(catalog):
    results = rerank(catalog, [(2, 0.5), (3, 0.9)], [1], [], 1.0, niche_weight=1)
    assert [row["steam_app_id"] for row in results] == [2, 3]


def test_duplicates_use_highest_similarity_and_unique_title(catalog):
    results = rerank(catalog, [(2, 0.3), (2, 0.8), (4, 0.9)], [1], [], 1.0)
    assert len(results) == 1
    assert results[0]["steam_app_id"] == 4


def test_invalid_similarity_is_not_silently_accepted(catalog):
    with pytest.raises(ValueError):
        rerank(catalog, [{"steam_app_id": 2, "similarity_score": 5}], [1], [], 0.5)
