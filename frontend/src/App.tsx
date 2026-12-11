import { useRef, useState, type WheelEvent } from "react";
import { AdditionPanel } from "./components/AdditionPanel";
import { GameSearch } from "./components/GameSearch";
import { HowItWorks } from "./components/HowItWorks";
import { levels, NicheScale } from "./components/NicheScale";
import { RecommendationCard, steamHeaderUrl } from "./components/RecommendationCard";
import { getGameDetails, getRecommendations } from "./services/api";
import { demoDetails, demoGames, demoRecommendations } from "./data/demoData";
import type { GameDetails, GameSummary, Recommendation } from "./types/game";

const displayMatchStrength = (score: number) => Math.min(99, Math.round(50 + 50 * Math.sqrt(Math.max(0, score))));
const landingDepths = [
  { label: "Above Ground", recommendationIndex: 0 },
  { label: "Caverns", recommendationIndex: 2 },
  { label: "Buried Treasure", recommendationIndex: 4 },
];
const landingFavorites = [demoGames[0], demoGames[2], demoGames[4]];

export default function App() {
  const [step, setStep] = useState(0);
  const [selected, setSelected] = useState<GameSummary[]>([]);
  const [depth, setDepth] = useState(2);
  const [recommendations, setRecommendations] = useState<Recommendation[]>([]);
  const [activeGame, setActiveGame] = useState<Recommendation | null>(null);
  const [gameDetails, setGameDetails] = useState<GameDetails | null>(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [detailsError, setDetailsError] = useState("");
  const [removingGameId, setRemovingGameId] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [requestOpen, setRequestOpen] = useState(false);
  const [requestTitle, setRequestTitle] = useState("");
  const [demoMode, setDemoMode] = useState(false);
  const [demoNotice, setDemoNotice] = useState(false);
  const [showHow, setShowHow] = useState(false);
  const [landingDepth, setLandingDepth] = useState(1);
  const depthWheelLocked = useRef(false);

  const startReal = () => { setDemoMode(false); setDemoNotice(false); setSelected([]); setRecommendations([]); setActiveGame(null); setStep(1); setShowHow(false); };
  const startDemo = () => { setDemoMode(true); setDemoNotice(false); setSelected(demoGames); setRecommendations([]); setActiveGame(null); setStep(1); };
  const blockDemoEdit = () => { setDemoNotice(true); };
  const selectLandingDepth = (index: number) => {
    setLandingDepth(index);
    setDepth(landingDepths[index].recommendationIndex);
  };
  const changeDepthWithWheel = (event: WheelEvent<HTMLElement>) => {
    event.preventDefault();
    if (depthWheelLocked.current || Math.abs(event.deltaY) <= Math.abs(event.deltaX) || Math.abs(event.deltaY) < 8) return;
    depthWheelLocked.current = true;
    setDepth((current) => Math.max(0, Math.min(levels.length - 1, current + (event.deltaY > 0 ? 1 : -1))));
    window.setTimeout(() => { depthWheelLocked.current = false; }, 220);
  };

  const addGame = (game: GameSummary) => {
    if (demoMode) { blockDemoEdit(); return; }
    if (selected.length < 5 && !selected.some((item) => item.steam_app_id === game.steam_app_id)) setSelected([...selected, game]);
  };
  const openRequest = (title = "") => { setRequestTitle(title); setRequestOpen(true); };
  const removeGame = (steamAppId: number) => {
    if (demoMode) { blockDemoEdit(); return; }
    if (removingGameId !== null) return;
    setRemovingGameId(steamAppId);
    window.setTimeout(() => {
      setSelected((games) => games.filter((game) => game.steam_app_id !== steamAppId));
      setRemovingGameId(null);
    }, 320);
  };
  const generate = async () => {
    if (!selected.length) { setError("Choose at least one game before continuing."); setStep(1); return; }
    if (demoMode) { setRecommendations(demoRecommendations[depth]); setStep(3); return; }
    setLoading(true); setError("");
    try {
      const result = await getRecommendations({ steam_app_ids: selected.map((game) => game.steam_app_id), niche_preference: levels[depth].value, limit: 9 });
      setRecommendations(result.recommendations);
      setStep(3);
    } catch (err) { setError(err instanceof Error ? err.message : "The recommendation service is unavailable."); }
    finally { setLoading(false); }
  };
  const inspectGame = async (game: Recommendation) => {
    setActiveGame(game); setGameDetails(null); setDetailsError(""); setStep(4); setDetailsLoading(true);
    if (demoMode) { setGameDetails(demoDetails[game.steam_app_id] ?? null); setDetailsLoading(false); return; }
    try { setGameDetails(await getGameDetails(game.steam_app_id)); }
    catch (error) {
      setGameDetails(null);
      const message = error instanceof Error ? error.message : "Metadata request failed";
      setDetailsError(message.includes("404") ? "The metadata route is not running. Restart the Lodestone API and try again." : message);
    }
    finally { setDetailsLoading(false); }
  };

  if (showHow) return <HowItWorks onBack={() => setShowHow(false)} onStart={startReal} />;

  return <div className={`app depth-${depth} wizard-app ${demoMode ? "demo-mode" : ""}`}>
    <div className="ambient-particles" aria-hidden="true">{Array.from({ length: 18 }, (_, index) => <i key={index} />)}</div>
    <header>
      <button className="wordmark wordmark-button" type="button" onClick={() => setStep(0)}>LODESTONE<span /></button>
      <div className="step-status" aria-label={`Step ${Math.min(step + 1, 4)} of 4`}><span className={step >= 0 ? "active" : ""} /><span className={step >= 1 ? "active" : ""} /><span className={step >= 2 ? "active" : ""} /><span className={step >= 3 ? "active" : ""} /></div>
      {demoMode && <span className="demo-badge">Offline demo</span>}
      <button className="header-request" type="button" onClick={() => openRequest()} aria-haspopup="dialog">Request a game</button>
    </header>

    <main className="slide-viewport">
      <div className="slide-track" style={{ transform: `translateX(-${step * 100}vw)` }}>
        <section className="slide landing-slide" aria-hidden={step !== 0}>
          <div className="slide-inner landing-inner">
            <div className="landing-copy"><span className="eyebrow">Independent Game Discovery</span><h1><strong>Lodestone</strong><small>Niche Game Finder</small></h1><p>Pick your current favorites and find your next ones.</p><div className="landing-actions"><button className="primary slide-cta" type="button" onClick={startReal}>Start Exploring</button><button className="secondary-button" type="button" onClick={startDemo}>Try the Demo</button><button className="secondary-button how-button" type="button" onClick={() => setShowHow(true)}>How It Works</button></div></div>
            <aside className="landing-preview" aria-label="Quick recommendation preview">
              <div className="preview-inputs"><div className="preview-heading"><span>Fixed Favorites</span></div><div className="preview-favorites">{landingFavorites.map((game) => <div className="preview-favorite" key={game.steam_app_id}><img src={steamHeaderUrl(game.steam_app_id)} alt="" /><strong>{game.name}</strong></div>)}</div></div>
              <div className="preview-depth"><span>Depth</span>{landingDepths.map((option, index) => <button type="button" className={landingDepth === index ? "active" : ""} aria-pressed={landingDepth === index} onClick={() => selectLandingDepth(index)} key={option.label}><i>{String(index + 1).padStart(2, "0")}</i><strong>{option.label}</strong></button>)}</div>
              <div className="preview-results" key={landingDepth}><div className="preview-heading"><span>Recommendations</span></div><div className="preview-result-list">{demoRecommendations[landingDepths[landingDepth].recommendationIndex].slice(0, 3).map((game, index) => <a href={`https://store.steampowered.com/app/${game.steam_app_id}/`} target="_blank" rel="noopener noreferrer" key={game.steam_app_id}><b>{String(index + 1).padStart(2, "0")}</b><img src={steamHeaderUrl(game.steam_app_id)} alt="" /><span><strong>{game.name}</strong><small>{displayMatchStrength(game.score)}% match · {Math.round(game.positive_ratio * 100)}% positive</small></span></a>)}</div></div>
            </aside>
          </div>
        </section>

        <section className="slide selection-slide" aria-hidden={step !== 1}>
          <div className="slide-inner stage-layout"><div className="stage-copy"><span className="eyebrow">01 · Your games</span><h2>Top 5 all-timers<br />(on Steam)</h2><p>{demoMode ? "This fixed roguelike lineup keeps the presentation demo consistent and completely offline." : "Choose up to five games. We use them as the starting point for your search."}</p>{demoMode && <span className="demo-label">Demo lineup</span>}</div><div className="stage-control"><div className="demo-search-wrap"><GameSearch selected={selected} onSelect={addGame} onRequest={openRequest} disabled={demoMode} />{demoMode && <button className="demo-search-lock" type="button" onClick={blockDemoEdit} aria-label="Demo games are locked. Show full experience option." />}</div><div className="favorite-slots" aria-live="polite">{Array.from({ length: 5 }, (_, index) => { const game = selected[index]; return game ? <div className={`favorite-slot filled ${removingGameId === game.steam_app_id ? "removing" : ""}`} key={game.steam_app_id}><img src={steamHeaderUrl(game.steam_app_id)} alt="" onError={(event) => { event.currentTarget.style.display = "none"; }} /><span className="selected-shade" aria-hidden="true" /><strong>{game.name}</strong><button type="button" disabled={removingGameId !== null} aria-label={`Remove ${game.name}`} onClick={() => removeGame(game.steam_app_id)}>×</button></div> : <div className="favorite-slot empty" key={`empty-${index}`} aria-label={`Empty favorite slot ${index + 1}`}><span>{String(index + 1).padStart(2, "0")}</span><small>Empty slot</small></div>; })}</div>{demoNotice && <div className="demo-notice" role="status"><span>This lineup is fixed for the offline demo. Interested in choosing your own games?</span><button className="text-button" type="button" onClick={startReal}>Try the real thing</button></div>}{error && <p className="error" role="alert">{error}</p>}<div className="slide-actions"><button className="text-button" type="button" onClick={() => setStep(0)}>Back</button><button className="primary" type="button" disabled={!selected.length} onClick={() => { setError(""); setStep(2); }}>Choose depth</button></div></div></div>
        </section>

        <section className="slide depth-slide" aria-hidden={step !== 2} onWheel={changeDepthWithWheel}>
          <div className="slide-inner stage-layout"><div className="stage-copy"><span className="eyebrow">02 · Depth</span><h2>How deep would you like to dig?</h2><p>Find favorites or the next big thing.</p></div><div className="stage-control depth-control"><NicheScale index={depth} onChange={setDepth} /><div className="slide-actions"><button className="text-button" type="button" onClick={() => setStep(1)}>Back</button><button className="primary" type="button" disabled={loading} onClick={generate}>{loading ? "Calculating…" : "Calculate report"}</button></div>{error && <p className="error" role="alert">{error}</p>}</div></div>
        </section>

        <section className="slide report-slide" aria-hidden={step !== 3}>
          <div className="report-shell"><div className="report-heading"><div><span>Your Lodestone report</span><h2>{levels[depth].name}</h2></div><div className="report-actions"><button className="text-button" type="button" onClick={() => setStep(2)}>Adjust depth</button><button className="text-button" type="button" onClick={() => setStep(1)}>Change games</button></div></div><div className="taste-card"><span>Because you liked</span><div>{selected.map((game) => <strong key={game.steam_app_id}>{game.name}</strong>)}</div></div>{recommendations.length ? <div className="ranked-findings"><div className="top-three">{recommendations.slice(0, 3).map((game, index) => <RecommendationCard key={game.steam_app_id} game={game} rank={index + 1} featured onSelect={inspectGame} />)}</div><div className="remaining-six">{recommendations.slice(3, 9).map((game, index) => <RecommendationCard key={game.steam_app_id} game={game} rank={index + 4} onSelect={inspectGame} />)}</div></div> : <div className="empty-results"><h2>Nothing surfaced at this depth.</h2><p>Try another depth or a broader mix of games.</p></div>}</div>
        </section>

        <section className="slide detail-slide" aria-hidden={step !== 4}>
          {activeGame && <div className="detail-shell"><button className="text-button detail-back" type="button" onClick={() => setStep(3)}>Back to report</button><div className="detail-art"><img src={steamHeaderUrl(activeGame.steam_app_id)} alt="" onError={(event) => { event.currentTarget.style.display = "none"; }} /></div><div className="detail-copy"><span className="eyebrow">Recommendation {String(recommendations.findIndex((game) => game.steam_app_id === activeGame.steam_app_id) + 1).padStart(2, "0")}</span><h2>{activeGame.name}</h2>{detailsLoading ? <p className="metadata-status">Loading game details…</p> : gameDetails ? <><p className="game-description">{gameDetails.description}</p><p className="game-credits">{gameDetails.developers.length > 0 && <>Developed by <strong>{gameDetails.developers.join(", ")}</strong></>}{gameDetails.publishers.length > 0 && <> · Published by <strong>{gameDetails.publishers.join(", ")}</strong></>}{gameDetails.release_date && <> · {gameDetails.release_date}</>}</p></> : activeGame.description ? <p className="game-description">{activeGame.description}</p> : <p className="metadata-status metadata-error" role="alert">{detailsError || "Additional Steam details are unavailable right now."}</p>}<div className="detail-tags">{(gameDetails?.genres.length ? gameDetails.genres : activeGame.tags.split(",")).map((tag) => tag.trim()).filter(Boolean).slice(0, 8).map((tag) => <span key={tag}>{tag}</span>)}</div><dl><div><dt>Match strength</dt><dd>{displayMatchStrength(activeGame.score)}%</dd></div><div><dt>Positive reviews</dt><dd>{Math.round(activeGame.positive_ratio * 100)}%</dd></div><div><dt>Review count</dt><dd>{activeGame.review_count.toLocaleString()}</dd></div></dl><a className="primary steam-link" href={`https://store.steampowered.com/app/${activeGame.steam_app_id}/`} target="_blank" rel="noopener noreferrer">View on Steam</a></div></div>}
        </section>
      </div>
    </main>
    {requestOpen && <AdditionPanel initialTitle={requestTitle} onClose={() => setRequestOpen(false)} />}
  </div>;
}
