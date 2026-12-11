import type { Recommendation } from "../types/game";

const labels = ["Above ground", "Surface", "Caverns", "Hidden gem", "Buried treasure"];
const obscurityLabel = (score: number) => labels[Math.min(4, Math.floor(score * 5))];
export const steamHeaderUrl = (appId: number) => `https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/${appId}/header.jpg`;
const displayMatchStrength = (score: number) => Math.min(99, Math.round(50 + 50 * Math.sqrt(Math.max(0, score))));

export function RecommendationCard({ game, rank, featured = false, onSelect }: { game: Recommendation; rank: number; featured?: boolean; onSelect: (game: Recommendation) => void }) {
  const tags = game.tags.split(",").map((tag) => tag.trim()).filter(Boolean).slice(0, featured ? 4 : 2);
  return <button className={`recommendation-card ${featured ? "featured" : ""} rank-${rank}`} type="button" onClick={() => onSelect(game)} aria-label={`View details for ${game.name}`}>
    <img className="card-art" src={steamHeaderUrl(game.steam_app_id)} alt="" loading="lazy" onError={(event) => { event.currentTarget.style.display = "none"; }} />
    <span className="card-shade" aria-hidden="true" />
    <div className="rank">{String(rank).padStart(2, "0")}</div>
    <div className="card-main"><div className="card-title"><span>{obscurityLabel(game.niche_score)}</span><h3>{game.name}</h3></div><div className="tags">{tags.map((tag) => <span key={tag}>{tag}</span>)}</div><div className="card-meta"><b>{displayMatchStrength(game.score)}% match</b><span>{Math.round(game.positive_ratio * 100)}% positive</span><span>{game.review_count.toLocaleString()} reviews</span><em>Details</em></div></div>
  </button>;
}
