export interface GameSummary {
  steam_app_id: number;
  name: string;
  tags: string;
  niche_score: number;
  positive_ratio: number;
  review_count: number;
}
export interface Recommendation extends GameSummary {
  similarity_score: number;
  niche_match: number;
  score: number;
  description?: string;
}
export interface RecommendationRequest {
  steam_app_ids: number[];
  niche_preference: number;
  exclude_steam_app_ids?: number[];
  limit?: number;
}
export interface RecommendationResponse {
  recommendations: Recommendation[];
  count: number;
  niche_preference: number;
}
export interface GameDetails {
  steam_app_id: number;
  description: string;
  developers: string[];
  publishers: string[];
  genres: string[];
  release_date: string;
}
export interface AdditionRequest {
  id: string;
  title: string;
  steamUrl: string;
  reviewCount: number;
  status: "pending" | "approved";
  submittedAt: string;
}
export interface AdditionRequestSubmission {
  title: string;
  steam_url: string;
  review_count: number;
}
