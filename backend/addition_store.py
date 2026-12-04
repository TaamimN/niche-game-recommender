"""Server-only access to Supabase-backed catalog addition requests."""

from __future__ import annotations

import os

import httpx


class AdditionStoreUnavailable(RuntimeError):
    pass


class DuplicateAdditionRequest(RuntimeError):
    pass


def is_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL", "").strip() and os.getenv("SUPABASE_SECRET_KEY", "").strip())


def _endpoint() -> str:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    if not url or not key:
        raise AdditionStoreUnavailable("Game request storage is not configured")
    return f"{url}/rest/v1/game_addition_requests"


def _headers(*, return_rows: bool = False) -> dict[str, str]:
    key = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    headers = {"apikey": key, "Content-Type": "application/json"}
    if return_rows:
        headers["Prefer"] = "return=representation"
    return headers


def list_approved_requests(limit: int) -> list[dict]:
    try:
        response = httpx.get(
            _endpoint(),
            headers=_headers(),
            params={
                "select": "id,title,steam_url,review_count,status,submitted_at",
                "status": "eq.approved",
                "order": "submitted_at.desc",
                "limit": str(limit),
            },
            timeout=8,
        )
    except httpx.RequestError as exc:
        raise AdditionStoreUnavailable("Game request storage is temporarily unavailable") from exc
    if response.is_error:
        raise AdditionStoreUnavailable("Game request storage returned an error")
    rows = response.json()
    if not isinstance(rows, list):
        raise AdditionStoreUnavailable("Game request storage returned invalid data")
    return rows


def create_request(payload: dict) -> dict:
    try:
        response = httpx.post(
            _endpoint(), headers=_headers(return_rows=True), json=payload, timeout=8,
        )
    except httpx.RequestError as exc:
        raise AdditionStoreUnavailable("Game request storage is temporarily unavailable") from exc
    if response.status_code == 409:
        raise DuplicateAdditionRequest("This game has already been submitted")
    if response.is_error:
        raise AdditionStoreUnavailable("Game request storage returned an error")
    rows = response.json()
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise AdditionStoreUnavailable("Game request storage returned invalid data")
    return rows[0]

