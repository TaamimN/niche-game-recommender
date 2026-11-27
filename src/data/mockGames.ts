import type { GameSummary, Recommendation } from "../types/game";

export const mockGames: GameSummary[] = [
  [367520, "Hollow Knight", "Metroidvania, Exploration, Atmospheric", .0154, .9704, 415946],
  [504230, "Celeste", "Precision Platformer, Pixel Graphics, Story Rich", .0494, .9747, 120602],
  [413150, "Stardew Valley", "Farming Sim, Life Sim, Relaxing", .0056, .9844, 886195],
  [588650, "Dead Cells", "Roguelite, Metroidvania, Action", .0382, .9708, 168464],
  [105600, "Terraria", "Sandbox, Survival, Crafting", .0037, .9748, 1409473],
  [753640, "Outer Wilds", "Exploration, Mystery, Space", .08, .95, 85000],
  [646570, "Slay the Spire", "Deckbuilding, Roguelike, Strategy", .0296, .9779, 182277],
  [632470, "Disco Elysium", "RPG, Narrative, Detective", .07, .93, 105000],
  [312520, "Rain World", "Survival, Platformer, Difficult", .22, .90, 44000],
  [553420, "TUNIC", "Action Adventure, Puzzle, Exploration", .31, .93, 16000],
  [1092790, "Inscryption", "Deckbuilding, Horror, Mystery", .12, .96, 125000],
  [653530, "Return of the Obra Dinn", "Mystery, Detective, Puzzle", .29, .96, 27000],
].map(([steam_app_id, name, tags, niche_score, positive_ratio, review_count]) => ({ steam_app_id, name, tags, niche_score, positive_ratio, review_count })) as GameSummary[];

const seeds: [number, string, string, number, number, string][] = [
  [8190,"Just Cause 2","Open World, Action, Sandbox",.1561,.9066,"An open-world action game with a strong sandbox focus."],
  [4500,"S.T.A.L.K.E.R.: Shadow of Chernobyl","Atmospheric, Post-apocalyptic, Survival",.1832,.9465,"Atmospheric exploration and survival in a hostile open world."],
  [200710,"Torchlight II","Action RPG, Dungeon Crawler, Co-op",.1511,.9276,"A loot-driven action RPG built for replayable dungeon runs."],
  [225080,"Brothers - A Tale of Two Sons","Adventure, Story Rich, Puzzle",.1518,.9445,"A compact narrative adventure centered on paired controls."],
  [12900,"AudioSurf","Music, Rhythm, Arcade",.3566,.9571,"A rhythm game that turns music into procedural tracks."],
  [26800,"Braid","Puzzle-Platformer, Time Manipulation, Indie",.3652,.9344,"A puzzle platformer built around manipulating time."],
  [102600,"Orcs Must Die!","Tower Defense, Action, Strategy",.3695,.9593,"Action combat and trap placement meet tower defense."],
  [94400,"Nidhogg","Local Multiplayer, Fighting, Swordplay",.3523,.899,"A fast competitive fencing game designed for short matches."],
  [1510,"Uplink","Hacking, Strategy, Cyberpunk",.5762,.9084,"A text-heavy hacking simulation with a cyberpunk setting."],
  [6310,"The Longest Journey","Adventure, Point & Click, Story Rich",.5891,.9,"A classic story-led point-and-click adventure."],
  [2610,"GUN","Western, Action, Open World",.5935,.9206,"A western action game with an open-world structure."],
  [80310,"Gemini Rue","Point & Click, Noir, Cyberpunk",.5706,.8841,"A noir point-and-click mystery in a cyberpunk world."],
  [31840,"Nancy Drew: Danger on Deception Island","Adventure, Puzzle, Detective",.7866,.9302,"A detective adventure driven by observation and puzzles."],
  [50000,"Nimbus","Racing, Puzzle, Physics",.781,.9405,"Physics-based racing with puzzle-like routes."],
  [47889,"Battlefield: Bad Company 2 Vietnam","Action, FPS, Historical",.7952,.9854,"A historical multiplayer expansion with strong community reviews."],
  [434660,"Octahedron: Transfixed Edition","Platformer, Music, Rhythm",.7532,.9037,"A rhythm-inflected precision platformer."],
  [451930,"qrth-phyl","Psychedelic, Experimental, Arcade",.9025,.9231,"An experimental arcade game with procedural presentation."],
  [847900,"DeathTolls Experience","Indie, VR, Documentary",.9099,.9167,"A small VR documentary experience."],
  [701970,"Sliding Blocks","Puzzle, Minimalist, Family Friendly",.9223,.9048,"A minimalist block puzzle game."],
  [1339310,"Solitaire 3D","Card Game, Strategy, Relaxing",.9149,1,"A small 3D take on traditional solitaire."],
];

export const mockRecommendations: Recommendation[] = seeds.map(([steam_app_id,name,tags,niche_score,positive_ratio,description], i) => ({
  steam_app_id, name, tags, niche_score, positive_ratio, description, review_count: Math.max(17, 50739 - i * 2600),
  similarity_score: Math.max(.62, .92 - i * .012), niche_match: .9, score: Math.max(.6, .9 - i * .013),
}));
