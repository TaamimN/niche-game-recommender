import type { Recommendation } from "../types/game";

const labels = ["Surface level", "Between rocks", "Caverns", "Hidden gem", "Buried treasure"];
const obscurityLabel = (score: number) => labels[Math.min(4, Math.floor(score * 5))];

export function RecommendationCard({ game, rank }: { game: Recommendation; rank: number }) {
  const tags = game.tags.split(",").map((tag) => tag.trim()).filter(Boolean).slice(0, 4);
  return <article className="recommendation-card">
    <div className="rank">{String(rank).padStart(2, "0")}</div>
    <div className="card-main">
      <div className="card-title"><div><span>{obscurityLabel(game.niche_score)}</span><h3>{game.name}</h3></div><b>{Math.round(game.positive_ratio * 100)}% positive · {game.review_count.toLocaleString()} reviews</b></div>
      <p>{game.description ?? "A lesser-known game aligned with your selected titles and depth preference."}</p>
      <div className="tags">{tags.map((tag) => <span key={tag}>{tag}</span>)}</div>
      <div className="card-links"><details><summary>Why this surfaced</summary><p>Strong feature similarity to your selections, adjusted toward your chosen discovery depth.</p></details><a href={`https://store.steampowered.com/app/${game.steam_app_id}/`} target="_blank" rel="noopener noreferrer">View on Steam</a></div>
    </div>
  </article>;
}
