import type { AdditionRequest, AdditionRequestSubmission, GameDetails, GameSummary, RecommendationRequest, RecommendationResponse } from "../types/game";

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

interface AdditionRequestApiResponse {
  id: string;
  title: string;
  steam_url: string;
  review_count: number;
  status: "pending" | "approved";
  submitted_at: string;
}

function mapAdditionRequest(item: AdditionRequestApiResponse): AdditionRequest {
  return {
    id: item.id,
    title: item.title,
    steamUrl: item.steam_url,
    reviewCount: item.review_count,
    status: item.status,
    submittedAt: item.submitted_at,
  };
}

export async function getApprovedAdditionRequests(): Promise<AdditionRequest[]> {
  const items = await request<AdditionRequestApiResponse[]>("/addition-requests?limit=20");
  return items.map(mapAdditionRequest);
}

export async function submitAdditionRequest(payload: AdditionRequestSubmission): Promise<AdditionRequest> {
  const item = await request<AdditionRequestApiResponse>("/addition-requests", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return mapAdditionRequest(item);
}
