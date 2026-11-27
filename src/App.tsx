import { useRef, useState } from "react";
import { AdditionPanel } from "./components/AdditionPanel";
import { GameSearch } from "./components/GameSearch";
import { levels, NicheScale } from "./components/NicheScale";
import { RecommendationCard } from "./components/RecommendationCard";
import { getRecommendations, isUsingMockApi } from "./services/api";
import type { GameSummary, Recommendation } from "./types/game";

export default function App() {
  const [selected, setSelected] = useState<GameSummary[]>([]);
  const [depth, setDepth] = useState(2);
  const [recommendations, setRecommendations] = useState<Recommendation[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [requestOpen, setRequestOpen] = useState(false);
  const [requestTitle, setRequestTitle] = useState("");
  const resultsRef = useRef<HTMLElement>(null);

  const addGame = (game: GameSummary) => { if (selected.length < 5 && !selected.some((g) => g.steam_app_id === game.steam_app_id)) setSelected([...selected, game]); };
  const openRequest = (title = "") => { setRequestTitle(title); setRequestOpen(true); window.setTimeout(() => document.getElementById("request-title")?.scrollIntoView({ behavior: "smooth" }), 0); };
  const generate = async () => {
    if (!selected.length) { setError("Choose at least one game before digging."); return; }
    setLoading(true); setError("");
    try {
      const result = await getRecommendations({ steam_app_ids: selected.map((game) => game.steam_app_id), niche_preference: levels[depth].value, limit: 20 });
      setRecommendations(result.recommendations);
      window.setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 30);
    } catch (err) { setError(err instanceof Error ? err.message : "The recommendation service is unavailable."); }
    finally { setLoading(false); }
  };

  return <>
    <header><a className="wordmark" href="#top">LODESTONE<span /></a><nav><button type="button" onClick={() => openRequest()}>Requested additions</button><a href="#about">About</a></nav></header>
    <main id="top">
      <section className="intro"><span className="eyebrow">Independent game discovery</span><h1>Find the games<br />worth digging for.</h1><p>Start with what you love. Choose how far below the surface you want to go.</p></section>
      <section className="finder" aria-label="Recommendation controls">
        <div className="selection-column">
          <GameSearch selected={selected} onSelect={addGame} onRequest={openRequest} />
          <div className="selected-list" aria-live="polite">{selected.length ? selected.map((game) => <div key={game.steam_app_id}><span>{game.name}</span><button type="button" aria-label={`Remove ${game.name}`} onClick={() => setSelected(selected.filter((item) => item.steam_app_id !== game.steam_app_id))}>×</button></div>) : <p>Your selected games will collect here.</p>}</div>
          <div className="action-row"><button className="primary" type="button" disabled={loading} onClick={generate}>{loading ? "Digging…" : "Find games"}</button><small>{isUsingMockApi ? "Prototype results" : "Live catalog"}</small></div>
          {error && <p className="error" role="alert">{error}</p>}
        </div>
        <NicheScale index={depth} onChange={setDepth} />
      </section>

      {recommendations.length > 0 && <section className="results" ref={resultsRef}>
        <div className="section-heading"><div><span>Your Lodestone report</span><h2>{levels[depth].name}</h2></div><p>{recommendations.length} findings, ranked for you</p></div>
        <div className="results-list">{recommendations.map((game, index) => <RecommendationCard key={game.steam_app_id} game={game} rank={index + 1} />)}</div>
      </section>}
      {requestOpen && <AdditionPanel initialTitle={requestTitle} onClose={() => setRequestOpen(false)} />}
      <section className="about" id="about"><span>How it works</span><p>Lodestone compares the features of games you enjoy, then balances that similarity against your preferred level of obscurity. The model and niche scoring are still being calibrated.</p></section>
    </main>
    <footer><span>LODESTONE</span><p>A student project for finding overlooked games.</p></footer>
  </>;
}
