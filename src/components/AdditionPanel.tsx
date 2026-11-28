import { useEffect, useRef, useState } from "react";
import type { AdditionRequest } from "../types/game";

const STORAGE_KEY = "lodestone.session-additions.v1";
const steamPattern = /^https:\/\/store\.steampowered\.com\/app\/\d+(?:\/[^\s]*)?$/i;
const publicSuggestions = [
  { title: "Northern Journey", steamUrl: "https://store.steampowered.com/app/1639790/Northern_Journey/", reviewCount: 2500 },
  { title: "Moonring", steamUrl: "https://store.steampowered.com/app/2373630/Moonring/", reviewCount: 3000 },
  { title: "Void Stranger", steamUrl: "https://store.steampowered.com/app/2121980/Void_Stranger/", reviewCount: 1800 },
];

export function AdditionPanel({ initialTitle, onClose }: { initialTitle: string; onClose: () => void }) {
  const [title, setTitle] = useState(initialTitle);
  const [steamUrl, setSteamUrl] = useState("");
  const [reviewCount, setReviewCount] = useState("");
  const [message, setMessage] = useState("");
  const titleRef = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState<AdditionRequest[]>(() => {
    try { return JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "[]") as AdditionRequest[]; } catch { return []; }
  });

  useEffect(() => { setTitle(initialTitle); titleRef.current?.focus(); }, [initialTitle]);
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    document.addEventListener("keydown", closeOnEscape);
    return () => document.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  const submit = (event: React.FormEvent) => {
    event.preventDefault(); setMessage("");
    if (!steamPattern.test(steamUrl.trim())) { setMessage("Use a complete store.steampowered.com/app/… URL."); return; }
    const count = Number(reviewCount);
    if (!Number.isSafeInteger(count) || count < 0) { setMessage("Review count must be a whole number of zero or more."); return; }
    const appId = steamUrl.match(/\/app\/(\d+)/i)?.[1];
    if (pending.some((item) => item.steamUrl.includes(`/app/${appId}`))) { setMessage("You already submitted this game in this session."); return; }
    const item: AdditionRequest = { id: crypto.randomUUID(), title: title.trim().slice(0, 120), steamUrl: steamUrl.trim(), reviewCount: count, status: "pending", submittedAt: new Date().toISOString() };
    const next = [item, ...pending]; setPending(next); sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setTitle(""); setSteamUrl(""); setReviewCount(""); setMessage("Submitted for verification.");
  };

  return <div className="drawer-layer">
    <button className="drawer-backdrop" type="button" onClick={onClose} aria-label="Close request panel" />
    <aside className="addition-panel" role="dialog" aria-modal="true" aria-labelledby="request-title">
      <div className="section-heading"><div><span>Catalog maintenance</span><h2 id="request-title">Request a game</h2></div><button type="button" className="text-button" onClick={onClose}>Close</button></div>
      <p className="request-intro">Are you a small developer or an enjoyer of niche games? Suggest a game for the catalog and help it gain visibility with Lodestone users.</p>
      <form onSubmit={submit}>
        <label>Game title<input ref={titleRef} required maxLength={120} value={title} onChange={(event) => setTitle(event.target.value)} /></label>
        <label>Steam store URL<input required type="url" placeholder="https://store.steampowered.com/app/…" value={steamUrl} onChange={(event) => setSteamUrl(event.target.value)} /></label>
        <label>Number of Steam reviews<input required min="0" step="1" inputMode="numeric" type="number" value={reviewCount} onChange={(event) => setReviewCount(event.target.value)} /></label>
        <button className="primary" type="submit">Submit for verification</button>
      </form>
      {message && <p className="form-message" role="status">{message}</p>}
      {pending.length > 0 && <div className="pending-list session-list"><h3>Submissions this session</h3>{pending.map((item) => <div key={item.id}><span><strong>{item.title}</strong><small>{item.reviewCount.toLocaleString()} reviews</small></span><b>Pending</b></div>)}</div>}
      <div className="pending-list public-suggestions"><h3>Suggested by the community</h3>{publicSuggestions.map((item) => <a key={item.steamUrl} href={item.steamUrl} target="_blank" rel="noopener noreferrer"><span><strong>{item.title}</strong><small>{item.reviewCount.toLocaleString()} Steam reviews</small></span><b>Awaiting review</b></a>)}</div>
    </aside>
  </div>;
}
