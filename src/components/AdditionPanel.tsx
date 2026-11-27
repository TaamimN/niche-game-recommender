import { useEffect, useState } from "react";
import type { AdditionRequest } from "../types/game";

const STORAGE_KEY = "lodestone.pending-additions.v1";
const steamPattern = /^https:\/\/store\.steampowered\.com\/app\/\d+(?:\/[^\s]*)?$/i;

export function AdditionPanel({ initialTitle, onClose }: { initialTitle: string; onClose: () => void }) {
  const [title, setTitle] = useState(initialTitle);
  const [steamUrl, setSteamUrl] = useState("");
  const [rating, setRating] = useState(4);
  const [reviewCount, setReviewCount] = useState("");
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState<AdditionRequest[]>(() => {
    try { return JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]") as AdditionRequest[]; } catch { return []; }
  });
  useEffect(() => setTitle(initialTitle), [initialTitle]);

  const submit = (event: React.FormEvent) => {
    event.preventDefault(); setMessage("");
    if (!steamPattern.test(steamUrl.trim())) { setMessage("Use a complete store.steampowered.com/app/… URL."); return; }
    const count = Number(reviewCount);
    if (!Number.isSafeInteger(count) || count < 0) { setMessage("Review count must be a whole number of zero or more."); return; }
    const appId = steamUrl.match(/\/app\/(\d+)/i)?.[1];
    if (pending.some((item) => item.steamUrl.includes(`/app/${appId}`))) { setMessage("You already submitted this game from this browser."); return; }
    const item: AdditionRequest = { id: crypto.randomUUID(), title: title.trim().slice(0, 120), steamUrl: steamUrl.trim(), rating, reviewCount: count, status: "pending", submittedAt: new Date().toISOString() };
    const next = [item, ...pending]; setPending(next); localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    setTitle(""); setSteamUrl(""); setReviewCount(""); setMessage("Submitted for verification. It will appear publicly after maintainer approval.");
  };

  return <section className="addition-panel" aria-labelledby="request-title">
    <div className="section-heading"><div><span>Catalog maintenance</span><h2 id="request-title">Request an addition</h2></div><button type="button" className="text-button" onClick={onClose}>Close</button></div>
    <p>Know something we missed? Send it to the maintainers. Submitted details are treated as unverified.</p>
    <form onSubmit={submit}>
      <label>Game title<input required maxLength={120} value={title} onChange={(e) => setTitle(e.target.value)} /></label>
      <label>Steam store URL<input required type="url" placeholder="https://store.steampowered.com/app/…" value={steamUrl} onChange={(e) => setSteamUrl(e.target.value)} /></label>
      <label>Your rating<select value={rating} onChange={(e) => setRating(Number(e.target.value))}>{[5,4,3,2,1].map((n) => <option key={n} value={n}>{n} / 5</option>)}</select></label>
      <label>Number of Steam reviews<input required min="0" step="1" inputMode="numeric" type="number" value={reviewCount} onChange={(e) => setReviewCount(e.target.value)} /></label>
      <button className="primary" type="submit">Submit for verification</button>
    </form>
    {message && <p className="form-message" role="status">{message}</p>}
    {pending.length > 0 && <div className="pending-list"><h3>Your pending submissions</h3>{pending.map((item) => <div key={item.id}><span><strong>{item.title}</strong><small>Submitted {new Date(item.submittedAt).toLocaleDateString()}</small></span><b>Pending</b></div>)}</div>}
  </section>;
}
