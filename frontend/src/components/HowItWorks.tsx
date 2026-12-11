import { useRef, useState } from "react";
import gameMap from "../../../model/model-visuals/game-map.png";
import { AmbientParticles } from "./AmbientParticles";

const pages = ["Motivation", "Dataset", "Model", "System", "Research"];

export function HowItWorks({ onBack, onStart }: { onBack: () => void; onStart: () => void }) {
  const [page, setPage] = useState(0);
  const [previousPage, setPreviousPage] = useState(0);
  const [paletteTransitioning, setPaletteTransitioning] = useState(false);
  const [particleSweep, setParticleSweep] = useState({ id: 0, direction: "left" as "left" | "right" });
  const paletteTimer = useRef<number | null>(null);
  const move = (next: number) => {
    const boundedPage = Math.max(0, Math.min(pages.length - 1, next));
    if (boundedPage === page) return;
    setParticleSweep((current) => ({ id: current.id + 1, direction: boundedPage > page ? "left" : "right" }));
    setPreviousPage(page);
    setPage(boundedPage);
    setPaletteTransitioning(true);
    if (paletteTimer.current !== null) window.clearTimeout(paletteTimer.current);
    paletteTimer.current = window.setTimeout(() => setPaletteTransitioning(false), 650);
  };

  return <div className={`how-page palette-${page} ${paletteTransitioning ? "palette-transitioning" : ""}`}>
    {paletteTransitioning && <div className={`how-palette-transition from-palette-${previousPage}`} aria-hidden="true" />}
    <AmbientParticles sweepId={particleSweep.id} direction={particleSweep.direction} />
    <header className="how-header">
      <button className="wordmark wordmark-button" type="button" onClick={onBack}>LODESTONE<span /></button>
      <nav className="how-progress" aria-label="How Lodestone Works">{pages.map((label, index) => <button type="button" className={index === page ? "active" : ""} onClick={() => move(index)} aria-current={index === page ? "step" : undefined} key={label}><i>{String(index + 1).padStart(2, "0")}</i><span>{label}</span></button>)}</nav>
      <button className="header-request" type="button" onClick={onBack}>Back to Home</button>
    </header>
    <main className="how-viewport"><div className="how-track" style={{ transform: `translate3d(-${page * 100}vw,0,0)` }}>
      <section className="how-screen motivation-screen">
        <div className="how-heading"><span className="eyebrow">01 · Motivation</span><h1>Good games should not disappear quietly.</h1><p>Discovery should work for more than the games already at the top of a storefront.</p></div>
        <div className="motivation-cards" aria-label="People Lodestone serves">
          <article><b>01</b><span className="motivation-icon developer-icon" aria-hidden="true">{Array.from({ length: 9 }, (_, index) => <i key={index} />)}</span><h2>Small<br />Developers</h2><p>Give a finished game another path to visibility without a blockbuster marketing budget.</p></article>
          <article><b>02</b><span className="motivation-icon community-icon" aria-hidden="true"><i /><i /></span><h2>Game<br />Communities</h2><p>Keep co-op, multiplayer, server-based, and community-driven favorites discoverable.</p></article>
          <article><b>03</b><span className="motivation-icon player-icon" aria-hidden="true"><i /><i /></span><h2>Curious<br />Players</h2><p>Start with familiar favorites, then choose how obscure the next discovery should be.</p></article>
        </div>
      </section>

      <section className="how-screen">
        <div className="how-heading"><span className="eyebrow">02 · Dataset</span><h1>Turn inconsistent listings into one catalog.</h1><p>We combine Steam metadata and activity into seven fields for ranking and display.</p></div>
        <div className="how-visual-grid dataset-layout">
          <div className="dataset-figure" aria-label="Two source datasets converging into Lodestone's cleaned model table"><svg viewBox="0 0 840 430" role="img"><defs><marker id="dataset-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z" /></marker></defs>
            <g className="data-box source-box"><rect x="20" y="35" width="245" height="120" /><text x="142" y="66">Descriptions Dataset</text><text className="row" x="142" y="94">name | genres | categories</text><text className="row" x="142" y="117">tags | search_tags</text><text className="note" x="142" y="141">repeated rows per search term</text></g>
            <g className="data-box source-box"><rect x="20" y="275" width="245" height="120" /><text x="142" y="306">Steam Dataset</text><text className="row" x="142" y="334">appID | positive | negative</text><text className="row" x="142" y="357">release_date</text><text className="note" x="142" y="381">activity + stable identifier</text></g>
            <path className="data-edge" d="M265 95C330 95 320 170 375 180" /><text className="edge-label" x="323" y="119">metadata rows</text><path className="data-edge" d="M265 335C330 335 320 260 375 250" /><text className="edge-label" x="322" y="322">Steam records</text>
            <g className="data-box process-box"><rect x="375" y="150" width="190" height="130" /><text x="470" y="180">Preprocessing</text><text className="row" x="470" y="207">group search tags</text><text className="row" x="470" y="230">normalize + join names</text><text className="row" x="470" y="253">deduplicate + validate</text></g>
            <path className="data-edge" d="M565 215H665" /><text className="edge-label" x="615" y="201">clean rows</text>
            <g className="data-box output-box"><rect x="665" y="75" width="165" height="280" /><text x="747" y="105">Model Table</text><text className="row" x="747" y="136">steam_app_id</text><text className="row" x="747" y="160">name</text><text className="row" x="747" y="184">combined_features</text><text className="row" x="747" y="208">display tags</text><text className="row" x="747" y="232">review count</text><text className="row" x="747" y="256">positive ratio</text><text className="row" x="747" y="280">niche score</text><text className="note" x="747" y="326">1,614 games</text></g>
          </svg></div>
          <div className="how-copy"><p>We adapted <a href="https://huggingface.co/datasets/haritzpuerto/steam-product-descriptions" target="_blank" rel="noopener noreferrer">steam-product-descriptions</a> for genres, categories, tags, and search tags, then joined Steam IDs, review counts, and release dates from the <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank" rel="noopener noreferrer">FronkonGames Steam dataset</a>.</p><p>Preprocessing collapses repeated search-tag rows, normalizes names, keeps the highest-review duplicate, and drops 130 unmatched records rather than inventing IDs. <code>combined_features</code> concatenates all four descriptive fields into the document consumed by TF-IDF.</p><div className="field-reasons"><span><b>Model</b> combined features</span><span><b>Ranking</b> niche score</span><span><b>Display</b> name, ID, tags, reviews, positive ratio</span></div><aside><strong>Niche Score</strong><span>We calculate reviews per month, percentile-rank it, then invert that percentile. This accounts for age without letting blockbuster outliers compress almost every game near 1.0.</span></aside></div>
        </div>
      </section>

      <section className="how-screen model-screen">
        <div className="how-heading"><span className="eyebrow">03 · Model</span><h1>Map shared game DNA.</h1><p>Content-based neighbors work without collecting player histories.</p></div>
        <div className="how-copy model-copy"><p>TF-IDF maps <code>combined_features</code> to 2,727 coordinates. Rare tags gain weight; L2 normalization stops longer tag lists from dominating.</p><p><strong>Why cosine?</strong> Direction—not magnitude—captures shared weighted traits, making sparse comparisons fast and explainable.</p><div className="formula"><span>Candidate Similarity</span><b>mean(cosine(candidate, each favorite))</b></div><p>Other methods need user history, labels, or substantially more compute. Held-out genre recovery was roughly 3× random; sparse-tag games remain the main weakness.</p></div>
        <figure className="game-map-figure"><div className="game-map-crop"><img src={gameMap} alt="Two-dimensional projection of games grouped by feature similarity" /></div><figcaption>A 2D projection of the 2,727-dimensional feature space; nearby points have more similar metadata.</figcaption></figure>
      </section>

      <section className="how-screen system-screen">
        <div className="how-heading"><span className="eyebrow">04 · System</span><h1>Separate similarity from obscurity.</h1><p>A typed API coordinates search, ranking, metadata, and moderated requests.</p></div>
        <div className="how-visual-grid system-slide-layout">
          <div className="system-figure" aria-label="Lodestone system architecture"><svg viewBox="0 0 680 360" role="img"><defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z" /></marker></defs>
            <g className="node"><rect x="15" y="130" width="140" height="78" /><text x="85" y="160">React UI</text><text className="sub" x="85" y="182">Vercel</text></g><g className="node"><rect x="270" y="130" width="140" height="78" /><text x="340" y="160">FastAPI</text><text className="sub" x="340" y="182">Render</text></g><g className="node"><rect x="525" y="30" width="140" height="78" /><text x="595" y="60">TF-IDF + CSV</text><text className="sub" x="595" y="82">in-memory ranking</text></g><g className="node"><rect x="525" y="250" width="140" height="78" /><text x="595" y="280">Supabase</text><text className="sub" x="595" y="302">requests + feedback</text></g>
            <g className="edge"><path d="M155 150H270" /><path d="M270 190H155" /><path d="M410 145C455 145 475 69 525 69" /><path d="M525 93C475 93 455 185 410 185" /><path d="M410 187C465 187 470 277 525 277" /><path d="M525 309C465 309 455 203 410 203" /></g>
            <g className="labels"><text x="212" y="137">favorite IDs + depth</text><text x="212" y="211">ranked games</text><text className="label-end" x="472" y="82">vector query</text><text className="label-start" x="480" y="155">candidates + scores</text><text className="label-start" x="482" y="230">request / feedback</text><text className="label-end" x="455" y="290">status / suggestions</text></g>
          </svg></div>
          <div className="how-copy"><p>FastAPI keeps the Python/scikit-learn model in its native runtime while adding Pydantic validation, generated OpenAPI documentation, async-ready routes, and stateless endpoints that are straightforward to test and deploy.</p><p>The API receives favorite Steam IDs plus depth, retrieves 200 similarity candidates, and reranks them. Separate routes power title search and Steam metadata; CORS and strict request schemas constrain browser access and reject malformed fields.</p><div className="formula ranking-formula"><span>Final Ranking</span><b>0.65 × similarity + 0.35 × niche fit</b></div><p>Supabase provides persistent requests, row-level security, duplicate prevention, moderation states, and a future authentication path. Impressions, clicks, saves, accepts, and rejects could support evaluation, adaptive reranking, or a feedback-trained model.</p></div>
        </div>
      </section>

      <section className="how-screen research-screen">
        <div className="how-heading"><span className="eyebrow">05 · Research Extension</span><h1>See traits that metadata misses.</h1><p>Gameplay frames could add visual evidence when storefront tags are sparse or inconsistent.</p></div>
        <div className="how-visual-grid research-slide-layout">
          <div className="clip-figure" aria-label="Experimental CLIP pipeline connected to Lodestone ranking"><svg viewBox="0 0 720 390" role="img"><defs><marker id="clip-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z" /></marker></defs>
            <g className="clip-box"><rect x="15" y="30" width="150" height="68" /><text x="90" y="58">Steam Screenshots</text><text className="sub" x="90" y="78">sampled per game</text></g><path className="clip-edge" d="M165 64H230" /><text className="edge-label" x="198" y="52">frames</text><g className="clip-node"><circle cx="295" cy="64" r="52" /><text x="295" y="59">CLIP</text><text className="sub" x="295" y="78">image encoder</text></g><path className="clip-edge" d="M347 64H420" /><text className="edge-label" x="384" y="52">embeddings</text><g className="clip-box"><rect x="420" y="30" width="160" height="68" /><text x="500" y="58">Visual Profile</text><text className="sub" x="500" y="78">aggregated traits</text></g>
            <g className="clip-box"><rect x="15" y="235" width="165" height="68" /><text x="98" y="263">Combined Features</text><text className="sub" x="98" y="283">tags + genres + categories</text></g><path className="clip-edge" d="M180 269H275" /><text className="edge-label" x="228" y="256">TF-IDF vector</text><path className="clip-edge" d="M500 98V190H355V235" /><text className="edge-label" x="437" y="180">visual vector</text><g className="clip-box fusion-box"><rect x="275" y="235" width="165" height="68" /><text x="358" y="263">Feature Fusion</text><text className="sub" x="358" y="283">metadata + visuals</text></g><path className="clip-edge" d="M440 269H535" /><text className="edge-label" x="488" y="256">fused similarity</text><g className="clip-box"><rect x="535" y="235" width="165" height="68" /><text x="618" y="263">Lodestone Ranking</text><text className="sub" x="618" y="283">similarity + niche fit</text></g>
          </svg></div>
          <div className="how-copy"><p>CLIP places images and text descriptions in the same embedding space. We can encode screenshots, compare their vectors with prompts describing camera perspective, combat density, environment, or interface traits, and aggregate multiple frames into one game-level visual profile.</p><p>The <a href="https://huggingface.co/datasets/FronkonGames/steam-games-dataset" target="_blank" rel="noopener noreferrer">FronkonGames Steam dataset</a> supplied screenshot URLs for all 1,614 matched games in the screenshot-data branch. Feature fusion would combine that visual vector with the existing TF-IDF vector before similarity and niche reranking.</p><p>The research branch compares raw and centered CLIP embeddings, zero-shot prompt scores, logistic and MLP probes, alternative image encoders, frame budgets, and fusion weights. Game-level holdouts prevent frames from one title leaking across train and evaluation. Missing footage must remain “unknown,” never silently become a negative label.</p></div>
        </div>
      </section>
    </div></main>
    <footer className="how-controls"><button className="secondary-button" type="button" onClick={() => move(page - 1)} disabled={page === 0}>Back</button><span>{String(page + 1).padStart(2, "0")} / {String(pages.length).padStart(2, "0")}</span>{page < pages.length - 1 ? <button className="primary" type="button" onClick={() => move(page + 1)}>Continue</button> : <button className="primary" type="button" onClick={onStart}>Try Lodestone</button>}</footer>
  </div>;
}
