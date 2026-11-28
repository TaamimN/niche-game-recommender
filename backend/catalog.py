"""Load Alex's exported game catalog using only the standard library."""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_COLUMNS = {
    "steam_app_id", "name", "combined_features", "niche_score",
    "positive_ratio", "review_count", "tags"
}


@dataclass(frozen=True)
class Game:
    steam_app_id: int
    name: str
    combined_features: str
    niche_score: float
    positive_ratio: float
    review_count: int
    tags: str


def catalog_path() -> Path:
    """Prefer an explicit path, then the two names agreed on by the team."""
    configured = os.getenv("GAMES_CSV")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else ROOT / path

    for name in (
        "data/games_final.csv", "data/cleaned_games.csv",
        "games_final.csv", "cleaned_games.csv",
    ):
        path = ROOT / name
        if path.is_file():
            return path
    return ROOT / "data" / "games_final.csv"


def _unit_float(value: str, field: str, row: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Row {row}: invalid {field}") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"Row {row}: {field} must be between 0 and 1")
    return number


def _nonnegative_int(value: str, field: str, row: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Row {row}: invalid {field}") from exc
    if number < 0:
        raise ValueError(f"Row {row}: {field} must be nonnegative")
    return number


@lru_cache(maxsize=4)
def _read_catalog(path: str) -> dict[int, Game]:
    games: dict[int, Game] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Game CSV missing columns: {', '.join(sorted(missing))}")
        for number, record in enumerate(reader, start=2):
            try:
                steam_app_id = int(record["steam_app_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Row {number}: invalid steam_app_id") from exc
            name = (record["name"] or "").strip()
            if steam_app_id < 1 or not name:
                raise ValueError(f"Row {number}: steam_app_id must be positive and name nonempty")
            if steam_app_id in games:
                raise ValueError(f"Row {number}: duplicate steam_app_id {steam_app_id}")
            games[steam_app_id] = Game(
                steam_app_id=steam_app_id,
                name=name,
                combined_features=(record["combined_features"] or "").strip(),
                niche_score=_unit_float(record["niche_score"], "niche_score", number),
                positive_ratio=_unit_float(record["positive_ratio"], "positive_ratio", number),
                review_count=_nonnegative_int(record["review_count"], "review_count", number),
                tags=(record["tags"] or "").strip(),
            )
    if not games:
        raise ValueError("Game CSV has no rows")
    return games


def get_catalog() -> dict[int, Game]:
    return _read_catalog(str(catalog_path()))
