import { describe, expect, it } from "vitest";
import { getRecommendations, searchGames } from "./api";

describe("mock API", () => {
  it("searches games by title with Steam IDs", async () => {
    const results = await searchGames("hollow");
    expect(results[0]).toMatchObject({ steam_app_id: 367520, name: "Hollow Knight" });
  });

  it("returns twenty recommendations ranked for the selected niche level", async () => {
    const result = await getRecommendations({ steam_app_ids: [367520], niche_preference: .9, limit: 20 });
    expect(result.recommendations).toHaveLength(20);
    expect(result.recommendations[0].score).toBeGreaterThanOrEqual(result.recommendations[1].score);
    expect(result.recommendations.every((game) => game.steam_app_id > 0)).toBe(true);
  });
});
