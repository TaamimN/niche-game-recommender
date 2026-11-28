"""Narrow boundary between the HTTP API and Xavier's candidate model."""

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Iterable


class RecommenderUnavailable(RuntimeError):
    pass


def module_name() -> str:
    return os.getenv("RECOMMENDER_MODULE", "model.knn_model")


def is_model_available() -> bool:
    try:
        return importlib.util.find_spec(module_name()) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def get_similar_games(steam_app_ids: list[int], top_k: int = 200) -> Iterable:
    """Call get_similar_games(steam_app_ids, top_k) and accept lists or DataFrames."""
    name = module_name()
    try:
        module = importlib.import_module(name)
    except ImportError as exc:
        raise RecommenderUnavailable(
            f"Cannot import '{name}'. Set RECOMMENDER_MODULE to Xavier's Python module "
            "or use backend.demo_recommender during development."
        ) from exc

    candidate_fn = getattr(module, "get_similar_games", None)
    if not callable(candidate_fn):
        raise RecommenderUnavailable(
            f"'{name}' must define get_similar_games(steam_app_ids, top_k=200)."
        )

    candidates = candidate_fn(steam_app_ids, top_k=top_k)
    # Xavier may choose pandas DataFrame; avoid requiring pandas in the API itself.
    if hasattr(candidates, "to_dict"):
        candidates = candidates.to_dict(orient="records")
    if candidates is None or isinstance(candidates, (str, bytes, dict)):
        raise ValueError("Model must return a list of records or a DataFrame")
    return candidates
