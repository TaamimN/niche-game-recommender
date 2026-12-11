import { useEffect, useRef, useState } from "react";
import { searchGames } from "../services/api";
import type { GameSummary } from "../types/game";

interface Props { selected: GameSummary[]; onSelect: (game: GameSummary) => void; onRequest: (title: string) => void; disabled?: boolean; }

export function GameSearch({ selected, onSelect, onRequest, disabled = false }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<GameSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [searchError, setSearchError] = useState(false);
  const [open, setOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let active = true;
    if (disabled) { setResults([]); setLoading(false); setOpen(false); return; }
    if (query.trim().length >= 2) {
      setLoading(true);
      setSearchError(false);
    }
    const timer = window.setTimeout(async () => {
      if (query.trim().length < 2) { setResults([]); setLoading(false); return; }
      try { const found = await searchGames(query); if (active) setResults(found); }
      catch { if (active) { setResults([]); setSearchError(true); } }
      finally { if (active) setLoading(false); }
    }, 180);
    return () => { active = false; window.clearTimeout(timer); };
  }, [query, disabled]);

  const available = results.filter((game) => !selected.some((item) => item.steam_app_id === game.steam_app_id));
  const choose = (game: GameSummary) => { onSelect(game); setQuery(""); setOpen(false); inputRef.current?.focus(); };
  return <div className="search-wrap">
    <label htmlFor="game-search">Games you already like</label>
    <div className="search-field">
      <span aria-hidden="true">⌕</span>
      <input ref={inputRef} id="game-search" value={query} disabled={disabled || selected.length >= 5}
        placeholder={disabled ? "Demo lineup locked" : selected.length >= 5 ? "Five games selected" : "Search by game title"}
        autoComplete="off" role="combobox" aria-expanded={open && query.length >= 2}
        aria-controls="game-results" onFocus={() => setOpen(true)}
        onChange={(event) => { setQuery(event.target.value); setOpen(true); }} />
      <small>{selected.length}/5</small>
    </div>
    {open && query.trim().length >= 2 && <div className="search-menu" id="game-results" role="listbox">
      {loading ? <p className="menu-message">Searching the catalog…</p> : searchError ? <div className="menu-message"><strong>Catalog unavailable.</strong><span>Check that the Lodestone API is running and try again.</span></div> : available.length ? available.map((game) =>
        <button type="button" role="option" key={game.steam_app_id} onClick={() => choose(game)}>
          <span>{game.name}</span><small>{game.tags.split(",").slice(0, 2).join(" · ")}</small>
        </button>
      ) : <div className="menu-message">
        <strong>That game may be too niche for us.</strong>
        <span>It isn’t in our catalog yet.</span>
        <button className="text-button" type="button" onClick={() => onRequest(query.trim())}>Request its addition</button>
      </div>}
    </div>}
  </div>;
}
