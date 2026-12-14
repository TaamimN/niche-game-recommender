import type { GameDetails, GameSummary, Recommendation } from "../types/game";

export const demoGames: GameSummary[] = [
  { steam_app_id: 3240220, name: "Grand Theft Auto V", niche_score: .01, positive_ratio: .8474, review_count: 263029, tags: "Open World,Action,Multiplayer,Crime,Shooter,Third Person,Adventure,Racing,Sandbox,Co-op,PvP" },
  { steam_app_id: 730, name: "Counter-Strike 2", niche_score: .005, positive_ratio: .85, review_count: 2659722, tags: "FPS,Shooter,Multiplayer,Competitive,Action,Team-Based,eSports,Tactical,First-Person,PvP" },
  { steam_app_id: 2767030, name: "Marvel Rivals", niche_score: .015, positive_ratio: .75, review_count: 310723, tags: "Free to Play,Multiplayer,Hero Shooter,Third-Person Shooter,Superhero,PvP,Action,Team-Based,Competitive,Co-op" },
];

type DemoCandidate = Omit<Recommendation, "niche_match" | "score">;
const candidate = (steam_app_id:number,name:string,niche_score:number,positive_ratio:number,review_count:number,similarity_score:number,tags:string):DemoCandidate => ({
  steam_app_id, name, niche_score, positive_ratio, review_count, similarity_score, tags,
});

// Similarities come from the production TF-IDF space using the three Steam tag
// profiles above. The browser applies the same 65% similarity / 35% niche-fit rerank.
const shooterCandidates: DemoCandidate[] = [
  candidate(218230,"PlanetSide 2",.103,.8087,73694,.329233,"Free to Play,Massively Multiplayer,FPS,Shooter,Action,Open World,Multiplayer,Team-Based,Sci-fi,Tactical,War,First-Person,PvP,Co-op"),
  candidate(1922560,"Plants vs. Zombies™ Garden Warfare 2: Deluxe Edition",.0802,.9029,34295,.323528,"Hero Shooter,Third-Person Shooter,Zombies,PvP,Funny,Action,Shooter,Character Customization,Team-Based,Multiplayer,Co-op"),
  candidate(240,"Counter-Strike: Source",.0746,.9626,182234,.298868,"Shooter,Action,FPS,Multiplayer,Team-Based,First-Person,Tactical,Competitive,PvP,e-sports,Military"),
  candidate(552990,"World of Warships",.0419,.7703,146552,.302852,"Naval Combat,Free to Play,World War II,Multiplayer,Tactical,PvP,Military,Online Co-Op,Team-Based,Shooter"),
  candidate(10,"Counter-Strike",.066,.9743,250245,.285644,"Action,FPS,Multiplayer,Shooter,Classic,Team-Based,First-Person,Competitive,Tactical,e-sports,PvP"),
  candidate(1407200,"World of Tanks",.0438,.8262,87836,.295319,"Tanks,Free to Play,Action,Vehicular Combat,Military,PvP,Multiplayer,Team-Based,War,Tactical,Shooter"),
  candidate(10180,"Call of Duty®: Modern Warfare® 2 (2009)",.1431,.9316,58118,.285458,"Action,FPS,Multiplayer,Shooter,First-Person,Singleplayer,War,Military,Co-op,Online Co-Op,PvP"),
  candidate(33930,"Arma 2: Operation Arrowhead",.2455,.9241,22090,.340185,"Simulation,Military,Action,Multiplayer,Tactical,Realistic,Strategy,Shooter,FPS,Open World,War,Co-op,Team-Based"),
  candidate(444090,"Paladins®",.0167,.8498,346404,.302036,"Hero Shooter,Free to Play,Multiplayer,FPS,Shooter,Action,Team-Based,First-Person,PvP,Online Co-Op"),
  candidate(17080,"Tribes: Ascend",.3529,.8091,8585,.320363,"Free to Play,FPS,Action,Multiplayer,Shooter,Fast-Paced,Sci-fi,First-Person,Co-op,Competitive,Team-Based"),
  candidate(1238820,"Battlefield 3™",.1857,.6997,15360,.298845,"Action,Shooter,Singleplayer,FPS,Multiplayer,PvP,First-Person,Team-Based,Tactical,Destruction,Co-op,War"),
  candidate(433530,"Heliborne Collection",.4028,.7382,3869,.287828,"Military,Flight,Multiplayer,Co-op,Simulation,Realistic,War,Action,Tactical,Team-Based,Open World,Shooter"),
  candidate(728740,"Sniper Elite V2 Remastered",.3917,.7756,3387,.27349,"Sniper,Action,World War II,Stealth,Multiplayer,Co-op,Singleplayer,Shooter,FPS,Third-Person Shooter,Tactical"),
  candidate(1262600,"Need for Speed™ Rivals",.2437,.7494,8851,.253456,"Racing,Driving,Open World,Combat Racing,PvP,Multiplayer,Arcade,Third Person,Action,Co-op,Destruction"),
  candidate(209870,"Blacklight: Retribution",.2665,.7615,16411,.238816,"Free to Play,FPS,Multiplayer,Action,Shooter,Gun Customization,First-Person,Futuristic,Co-op,Sci-fi,Competitive"),
  candidate(22350,"BRINK",.3782,.6286,7953,.260351,"FPS,Action,Multiplayer,Parkour,Shooter,Character Customization,Free to Play,Class-Based,Co-op,Team-Based"),
  candidate(13560,"Tom Clancy's Splinter Cell®",.5157,.8772,3364,.251593,"Stealth,Action,Third Person,Singleplayer,Classic,Shooter,Adventure,Third-Person Shooter,Multiplayer,Tactical,Co-op"),
  candidate(1342790,"GangV | VR & PC Battle Royale",.6015,.6233,523,.29479,"Battle Royale,Open World,Multiplayer,Shooter,PvP,Action,Co-op,FPS,Third-Person Shooter,Crime,Heist,Racing"),
  candidate(3700,"Sniper Elite",.4892,.7655,3796,.243916,"Action,Sniper,Stealth,World War II,Third-Person Shooter,Singleplayer,Shooter,Multiplayer,War,FPS,Co-op,Tactical"),
  candidate(505740,"Eximius: Seize the Frontline",.5651,.7385,719,.272252,"Co-op,First-Person,Futuristic,Multiplayer,Online Co-Op,RTS,Sci-fi,Action,FPS,Strategy,Competitive,PvP,Hero Shooter"),
  candidate(1200,"Red Orchestra: Ostfront 41-45",.5725,.8718,2473,.265189,"World War II,Action,FPS,Realistic,Multiplayer,Singleplayer,Shooter,War,Tactical,Military,Team-Based"),
  candidate(212630,"Tom Clancy's Ghost Recon: Future Soldier™",.4152,.6968,5614,.263699,"Action,Stealth,Third-Person Shooter,Co-op,Tactical,Shooter,Multiplayer,Singleplayer,Futuristic,Military"),
  candidate(703970,"Protoball",.7569,.6818,110,.239166,"Sports,Action,e-sports,FPS,Competitive,Fast-Paced,Shooter,Arena Shooter,Hero Shooter,Third-Person Shooter,Futuristic"),
  candidate(15190,"Brothers in Arms: Road to Hill 30™",.5904,.8763,1916,.235127,"FPS,Action,Shooter,War,World War II,First-Person,Tactical,Singleplayer,Military,Multiplayer,Historical,Strategy"),
  candidate(761910,"Worbital",.6558,.8921,454,.185617,"Action RTS,PvP,Multiplayer,Singleplayer,Co-op,Space,Online Co-Op,RTS,Sci-fi,Action,Destruction,Strategy"),
  candidate(41300,"Altitude",.5799,.9192,1907,.223591,"Multiplayer,Flight,Side Scroller,Shooter,Strategy,PvP,Competitive,Arcade,Team-Based,Action"),
  candidate(970840,"OVERPASS™",.6996,.4148,229,.158149,"Offroad,Simulation,Automobile Sim,Sports,Physics,Racing,Realistic,Driving,Third Person,Competitive"),
  candidate(1639530,"Bitten! Someone has to be a villain",.9328,.5,10,.196007,"Party Game,Multiplayer,Social Deduction,Survival,Online Co-Op,Team-Based,Strategy,PvP,Zombies,Co-op"),
  candidate(1553480,"The Architect's Game",.9914,1,1,.215932,"Social Deduction,Casual,Co-op,First-Person,Multiplayer,Singleplayer,Puzzle,PvP,Stealth,Team-Based,Sci-fi"),
  candidate(384100,"Slybots: Frantic Zone",.8927,.8108,37,.17058,"Action,Local Multiplayer,Stealth,Top-Down Shooter,Robots,Singleplayer,Competitive,Shooter,Team-Based,Arena Shooter"),
  candidate(1332220,"Mightyy's FPS Aim Trainer",.8415,.8947,19,.197794,"FPS,Shooter,First-Person,Simulation,e-sports,Fast-Paced,Score Attack,Action,Difficult,Competitive"),
  candidate(1537540,"DICHOTOMY",.934,.9,10,.184226,"Multiplayer,Local Co-Op,Space,Survival,Social Deduction,Co-op,Team-Based,PvE,PvP,First-Person,Action,Sci-fi,Arena Shooter"),
  candidate(1941400,"Tonikk Tycoon",.8859,.8235,17,.147105,"Simulation,Casual,Strategy,Arcade,Automobile Sim,Puzzle,Sandbox,Shooter,FPS,First-Person"),
  candidate(47889,"Battlefield: Bad Company 2 Vietnam",.7952,.9854,205,.19523,"Action,FPS,Multiplayer,War,Singleplayer,Shooter,Co-op,First-Person,Historical,Destruction"),
];

const rankForDepth = (depth:number):Recommendation[] => {
  const target = .1 + .2 * depth;
  return shooterCandidates
    .map((game) => {
      const niche_match = 1 - Math.abs(game.niche_score - target);
      return { ...game, niche_match, score: .65 * game.similarity_score + .35 * niche_match };
    })
    .sort((a, b) => b.score - a.score || b.similarity_score - a.similarity_score)
    .slice(0, 9);
};

export const demoRecommendations: Record<number, Recommendation[]> = Object.fromEntries(
  Array.from({ length: 5 }, (_, depth) => [depth, rankForDepth(depth)]),
);

export const demoDetails: Record<number, GameDetails> = Object.fromEntries(
  shooterCandidates.map((game) => [game.steam_app_id, {
    steam_app_id: game.steam_app_id,
    description: `${game.name} surfaced because its Steam tags overlap with the demo's shooter, multiplayer, competitive, and open-world profile.`,
    developers: [],
    publishers: [],
    genres: game.tags.split(",").slice(0, 6),
    release_date: "",
  }]),
);
