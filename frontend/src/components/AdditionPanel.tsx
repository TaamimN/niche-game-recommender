import { useEffect, useRef, useState } from "react";
import { getApprovedAdditionRequests, submitAdditionRequest } from "../services/api";
import type { AdditionRequest } from "../types/game";

const STORAGE_KEY = "lodestone.session-additions.v1";
const steamPattern = /^https:\/\/store\.steampowered\.com\/app\/\d+(?:\/[^\s]*)?$/i;

export function AdditionPanel({ initialTitle, onClose }: { initialTitle: string; onClose: () => void }) {
  const [title, setTitle] = useState(initialTitle);
  const [steamUrl, setSteamUrl] = useState("");
  const [reviewCount, setReviewCount] = useState("");
  const [message, setMessage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [publicSuggestions, setPublicSuggestions] = useState<AdditionRequest[]>([]);
  const [suggestionsMessage, setSuggestionsMessage] = useState("Loading community suggestions…");
  const titleRef = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState<AdditionRequest[]>(() => {
    try { return JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "[]") as AdditionRequest[]; } catch { return []; }
  });

  useEffect(() => { setTitle(initialTitle); titleRef.current?.focus(); }, [initialTitle]);
  useEffect(() => {
    let active = true;
    getApprovedAdditionRequests()
      .then((items) => {
        if (!active) return;
        setPublicSuggestions(items);
        setSuggestionsMessage(items.length ? "" : "No approved community suggestions yet.");
      })
      .catch(() => { if (active) setSuggestionsMessage("Community suggestions are unavailable right now."); });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    document.addEventListener("keydown", closeOnEscape);
    return () => document.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault(); setMessage("");
    if (!steamPattern.test(steamUrl.trim())) { setMessage("Use a complete store.steampowered.com/app/… URL."); return; }
    const count = Number(reviewCount);
    if (!Number.isSafeInteger(count) || count < 0) { setMessage("Review count must be a whole number of zero or more."); return; }
    const appId = steamUrl.match(/\/app\/(\d+)/i)?.[1];
    if (pending.some((item) => item.steamUrl.includes(`/app/${appId}`))) { setMessage("You already submitted this game in this session."); return; }
    setSubmitting(true);
    try {
      const item = await submitAdditionRequest({ title: title.trim(), steam_url: steamUrl.trim(), review_count: count });
      const next = [item, ...pending]; setPending(next); sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      setTitle(""); setSteamUrl(""); setReviewCount(""); setMessage("Submitted for verification.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not submit this game right now.");
    } finally {
      setSubmitting(false);
    }
  };

  return <div className="drawer-layer">
    <button className="drawer-backdrop" type="button" onClick={onClose} aria-label="Close request panel" />
    <aside className="addition-panel" role="dialog" aria-modal="true" aria-labelledby="request-title">
      <div className="section-heading"><div><span>Catalog maintenance</span><h2 id="request-title">Request a game</h2></div><button type="button" className="text-button" onClick={onClose}>Close</button></div>
      <p className="request-intro">Are you a small developer or an enjoyer of niche games? Suggest a game for the catalog and help it gain visibility with Lodestone users.</p>
      <form onSubmit={submit}>
        <label>Game title<input ref={titleRef} required maxLength={120} value={title} onChange={(event) => setTitle(event.target.value)} /></label>
        <label>Steam store URL<input required type="url" placeholder="https://store.steampowered.com/app/…" value={steamUrl} onChange={(event) => setSteamUrl(event.target.value)} /></label>
        <label>Number of Steam reviews<input required min="0" max="2147483647" step="1" inputMode="numeric" type="number" value={reviewCount} onChange={(event) => setReviewCount(event.target.value)} /></label>
        <button className="primary" type="submit" disabled={submitting}>{submitting ? "Submitting…" : "Submit for verification"}</button>
      </form>
      {message && <p className="form-message" role="status">{message}</p>}
      {pending.length > 0 && <div className="pending-list session-list"><h3>Submissions this session</h3>{pending.map((item) => <div key={item.id}><span><strong>{item.title}</strong><small>{item.reviewCount.toLocaleString()} reviews</small></span><b>Pending</b></div>)}</div>}
      <div className="pending-list public-suggestions"><h3>Suggested by the community</h3>{suggestionsMessage && <p className="form-message" role="status">{suggestionsMessage}</p>}{publicSuggestions.map((item) => <a key={item.id} href={item.steamUrl} target="_blank" rel="noopener noreferrer"><span><strong>{item.title}</strong><small>{item.reviewCount.toLocaleString()} Steam reviews</small></span><b>Approved</b></a>)}</div>
    </aside>
  </div>;
}
