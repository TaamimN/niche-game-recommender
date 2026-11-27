"""Opt-in local stand-in for Xavier's model. NOT TF-IDF/KNN.

Uses Jaccard overlap of combined_features tokens only to exercise the entire
frontend -> API -> candidate generator -> reranker flow before integration.
"""

from __future__ import annotations

import re

from .catalog import get_catalog


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def get_similar_games(game_ids: list[int], top_k: int = 200) -> list[dict]:
    catalog = get_catalog()
    liked_tokens: set[str] = set()
    for app_id in game_ids:
        game = catalog.get(app_id)
        if game:
            liked_tokens.update(_tokens(game.combined_features))
    results = []
    for game in catalog.values():
        if game.app_id in game_ids:
            continue
        tokens = _tokens(game.combined_features)
        union = liked_tokens | tokens
        similarity = len(liked_tokens & tokens) / len(union) if union else 0.0
        results.append({"app_id": game.app_id, "similarity_score": similarity})
    results.sort(key=lambda record: (-record["similarity_score"], record["app_id"]))
    return results[:top_k]
