import type { GameDetails, GameSummary, RecommendationRequest, RecommendationResponse } from "../types/game";

const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}
export async function searchGames(query: string): Promise<GameSummary[]> {
  const clean = query.trim();
  if (!clean) return [];
  return request<GameSummary[]>(`/games?q=${encodeURIComponent(clean)}&limit=8`);
}
export async function getRecommendations(payload: RecommendationRequest): Promise<RecommendationResponse> {
  return request("/recommendations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
export async function getGameDetails(steamAppId: number): Promise<GameDetails> {
  return request(`/games/${steamAppId}/details`);
}
