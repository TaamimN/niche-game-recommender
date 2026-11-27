"""Stateless reranking: similarity and closeness to desired niche score."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from .catalog import Game


def _candidate_fields(row: object) -> tuple[object, object]:
    if isinstance(row, Mapping):
        return row.get("steam_app_id"), row.get("similarity_score", row.get("similarity"))
    if isinstance(row, (tuple, list)) and len(row) >= 2:
        return row[0], row[1]
    raise ValueError("Each candidate needs steam_app_id and similarity_score")


def rerank(
    catalog: dict[int, Game],
    candidates: Iterable,
    steam_app_ids: list[int],
    excluded_steam_app_ids: list[int],
    niche_preference: float,
    *,
    niche_weight: float = 0.35,
    limit: int = 20,
) -> list[dict]:
    """Combine TF-IDF cosine similarity with niche preference, then dedupe titles.

    score = (1 - niche_weight)*similarity + niche_weight*(1 - |niche - target|)
    All three terms are in [0, 1]; higher niche means more obscure.
    """
    if not (0 <= niche_weight <= 1):
        raise ValueError("niche_weight must be between 0 and 1")

    disallowed = set(steam_app_ids) | set(excluded_steam_app_ids)
    disallowed_names = {
        catalog[id_].name.casefold() for id_ in disallowed if id_ in catalog
    }
    best_per_id: dict[int, dict] = {}
    for row in candidates:
        raw_id, raw_sim = _candidate_fields(row)
        try:
            steam_app_id = int(raw_id)
            sim = float(raw_sim)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid model candidate steam_app_id or similarity_score") from exc
        if not math.isfinite(sim) or not 0 <= sim <= 1:
            raise ValueError("Model similarity_score must be within [0, 1]")
        game = catalog.get(steam_app_id)
        if game is None or steam_app_id in disallowed or game.name.casefold() in disallowed_names:
            continue

        niche_match = 1.0 - abs(game.niche_score - niche_preference)
        final_score = (1 - niche_weight) * sim + niche_weight * niche_match
        item = {
            "steam_app_id": steam_app_id,
            "name": game.name,
            "tags": game.tags,
            "niche_score": game.niche_score,
            "positive_ratio": game.positive_ratio,
            "review_count": game.review_count,
            "similarity_score": round(sim, 6),
            "niche_match": round(niche_match, 6),
            "score": round(final_score, 6),
        }
        if steam_app_id not in best_per_id or item["score"] > best_per_id[steam_app_id]["score"]:
            best_per_id[steam_app_id] = item

    ranked = sorted(
        best_per_id.values(),
        key=lambda item: (-item["score"], -item["similarity_score"], item["steam_app_id"]),
    )
    unique_titles = set()
    results = []
    for game in ranked:
        name = game["name"].casefold()
        if name in unique_titles:
            continue
        unique_titles.add(name)
        results.append(game)
        if len(results) == limit:
            break
    return results
