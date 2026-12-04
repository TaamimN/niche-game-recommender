import { afterEach, describe, expect, it, vi } from "vitest";
import { getApprovedAdditionRequests, getGameDetails, getRecommendations, searchGames, submitAdditionRequest } from "./api";

afterEach(() => vi.unstubAllGlobals());

describe("API client", () => {
  it("encodes catalog searches", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify([]), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await searchGames("Hollow Knight");
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/games?q=Hollow%20Knight&limit=8", undefined);
  });

  it("posts the finalized recommendation contract", async () => {
    const body = { recommendations: [], count: 0, niche_preference: .7 };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const payload = { steam_app_ids: [367520], niche_preference: .7, limit: 20 };
    await getRecommendations(payload);
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/recommendations", expect.objectContaining({
      method: "POST",
      body: JSON.stringify(payload),
    }));
  });

  it("surfaces API errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "Model unavailable" }), { status: 503 })));
    await expect(searchGames("Celeste")).rejects.toThrow("Model unavailable");
  });

  it("loads server-side Steam metadata", async () => {
    const body = { steam_app_id: 367520, description: "A game", developers: ["Studio"], publishers: [], genres: ["Indie"], release_date: "" };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await expect(getGameDetails(367520)).resolves.toEqual(body);
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/games/367520/details", undefined);
  });

  it("loads and maps approved community suggestions", async () => {
    const body = [{ id: "request-1", title: "Small Game", steam_url: "https://store.steampowered.com/app/9/", review_count: 12, status: "approved", submitted_at: "2026-12-03T12:00:00Z" }];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 200 })));
    await expect(getApprovedAdditionRequests()).resolves.toEqual([{
      id: "request-1", title: "Small Game", steamUrl: "https://store.steampowered.com/app/9/", reviewCount: 12, status: "approved", submittedAt: "2026-12-03T12:00:00Z",
    }]);
  });

  it("submits a catalog addition request", async () => {
    const response = { id: "request-2", title: "Tiny Game", steam_url: "https://store.steampowered.com/app/10/", review_count: 3, status: "pending", submitted_at: "2026-12-03T12:00:00Z" };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(response), { status: 201 }));
    vi.stubGlobal("fetch", fetchMock);
    const payload = { title: "Tiny Game", steam_url: "https://store.steampowered.com/app/10/", review_count: 3 };
    await submitAdditionRequest(payload);
    expect(fetchMock).toHaveBeenCalledWith("http://localhost:8000/addition-requests", expect.objectContaining({
      method: "POST", body: JSON.stringify(payload),
    }));
  });
});
