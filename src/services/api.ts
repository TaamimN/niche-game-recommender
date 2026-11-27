import { mockGames, mockRecommendations } from "../data/mockGames";
import type { GameSummary, RecommendationRequest, RecommendationResponse } from "../types/game";

const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const USE_MOCK_API = import.meta.env.VITE_USE_MOCK_API !== "false";
const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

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
  if (!USE_MOCK_API) return request<GameSummary[]>(`/games?q=${encodeURIComponent(clean)}&limit=8`);
  await wait(120);
  return mockGames.filter((g) => g.name.toLowerCase().includes(clean.toLowerCase())).slice(0, 8);
}
export async function getRecommendations(payload: RecommendationRequest): Promise<RecommendationResponse> {
  if (!USE_MOCK_API) return request("/recommendations", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
  await wait(700);
  const recommendations = mockRecommendations.map((game) => {
    const niche_match = 1 - Math.abs(game.niche_score - payload.niche_preference);
    return { ...game, niche_match, score: .65 * game.similarity_score + .35 * niche_match };
  }).sort((a, b) => b.score - a.score).slice(0, payload.limit ?? 20);
  return { recommendations, count: recommendations.length, niche_preference: payload.niche_preference };
}

export const isUsingMockApi = USE_MOCK_API;
