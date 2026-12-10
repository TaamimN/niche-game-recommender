# How Lodestone's model works

Lodestone recommends games using a **k-nearest neighbors (KNN) model** built on each game's Steam tags.
You pick up to 5 games you like. The model finds the games whose tags line up most closely with yours
and hands the top 200 to the ranking step, which pushes smaller "hidden gem" games up.

- Model code: [`model/knn_model.py`](../../model/knn_model.py)
- Checks and numbers: [`model/evaluate.py`](../../model/evaluate.py)
- Data: [`data/cleaned_games.csv`](../../data/cleaned_games.csv) (1,614 Steam games)

> The step-by-step pictures use a **simplified example**: 4 games and 8 of the 2,727 tags the real model uses.
> The method is the same; the real scores are smaller because real games share fewer of their many tags.

---

## 1. What the model is

Picture every game as a dot on a map, where games with similar tags sit close together.
KNN means: give it the games you love, and it returns the **k nearest** dots. We keep k = 200.

![Map of all 1,614 games. A souls-like player's picks are orange; the model's top matches are green.](images/game-map.png)

*Real map of our dataset. Orange = a player's picks (Dark Souls III, Elden Ring, Sekiro, Hollow Knight, Dark Souls II). Green = the model's top matches. Only nearness on the map means something; the directions don't.*

There is **no training**. The model just measures how close games are, so adding new games only means rebuilding it, which takes seconds.

---

## 2. The steps the model takes

**Step 1 · Every game is a list of tags.** The model never looks at pictures, prices, or reviews.

![Step 1: games as tag lists](images/01-tags.png)

**Step 2 · Yes/no grid.** One column per tag: 1 = the game has it, 0 = it doesn't. Each row is that game's *vector* (a list of numbers in a fixed order).

![Step 2: yes/no grid](images/02-yes-no-grid.png)

**Step 3 · TF-IDF weights.** Rare tags count more than common ones, and each row is scaled to the same size. (Section 4 shows exactly how.)

![Step 3: TF-IDF weights](images/03-tfidf-weights.png)

**Step 4 · Compare.** Multiply two games tag by tag, then add it up. That total is the match score.

![Step 4: compare with cosine similarity](images/04-compare.png)

**Step 5 · Keep the nearest.** Sort every game by score and keep the top k.

![Step 5: nearest neighbors](images/05-nearest.png)

---

## 3. How it uses our data and gives an output

1. `knn_model.py` loads `data/cleaned_games.csv` and reads the `combined_features` column (tags, genres, Steam features).
2. It turns every game into a TF-IDF vector (steps 2–3).
3. The API calls `get_similar_games(steam_app_ids, top_k=200)` with the player's 1–5 picks.
4. The model scores every game against each pick, **averages** the scores, removes the picks themselves, and returns the top 200 as `[{"steam_app_id": ..., "similarity_score": ...}]`.
5. The ranking step (`backend/ranking.py`) reorders those 200 using each game's niche score and the depth the player chose. The site shows the result.

The model only uses tags. Reviews and popularity are left to the ranking step on purpose, so the model's job stays "find similar games" and nothing else.

---

## 4. Where the numbers come from

### 4a. Tag weights (TF-IDF)

```
weight = 1 + ln( (1 + 1,614) ÷ (1 + games with the tag) )
```

1,614 is the number of games in our dataset. `ln` (natural log) shrinks big gaps, so a very rare tag counts about 4× more than a very common one, not 77×.

| Tag | Games with it | 1,615 ÷ (games + 1) | ln( … ) | + 1 = weight |
|---|---:|---:|---:|---:|
| souls-like | 37 | 42.5 | 3.75 | **4.75** |
| farming sim | 16 | 95.0 | 4.55 | **5.55** |
| singleplayer | 1,243 | 1.30 | 0.26 | **1.26** |

The "TF" (term frequency) part is just the 1 or 0 from step 2, because a game has each tag once or not at all.

### 4b. Scaling each row

Dark Souls III's weights are 4.75, 4.17, 2.70, 5.30, 1.26.
Its size is √(4.75² + 4.17² + 2.70² + 5.30² + 1.26²) = **8.77**.
Dividing each weight by 8.77 gives **0.54, 0.48, 0.31, 0.60, 0.14**, the numbers in step 3.
Scaling stops a game with 40 tags from winning just because it has more tags.

![How one cell (0.54) was calculated](images/03b-weight-detail.png)
![The weight math in full](images/06-math-weights.png)

### 4c. Match score (cosine similarity)

Because every row has the same size, multiplying two rows tag by tag and adding gives a score between **0** (no shared tags) and **1** (identical tags):

```
Dark Souls III vs Wo Long:
0.54×0.68 + 0.48×0.60 + 0.31×0.39 + 0.14×0.18
= 0.37 + 0.29 + 0.12 + 0.03 = 0.80
```

With several picks, the model scores each pick and takes the **average**.
Real example: Wo Long scores 0.40, 0.51, 0.33, 0.22, 0.38 against the five souls-like picks, which averages to **0.368**, the #1 result.

![How the 0.80 score was added up](images/04b-score-detail.png)

### 4d. The "Match strength %" on the site

This is **not** the raw similarity. The ranking step mixes it with niche fit, and the site stretches it into a percentage:

```
final score     = 0.65 × similarity + 0.35 × niche fit
match strength  = 50 + 50 × √(final score), capped at 99%
```

So 85% means "a strong final score," not "85% of tags shared."

![From multiply-and-add to a match score](images/07-math-match-score.png)

---

## 5. Does it work?

From `python model/evaluate.py` (run on 12/10/2026, 500 pretend players):

| Genre | Random picks | Our model |
|---|---:|---:|
| Strategy | 27% | **84%** |
| Sports | 11% | **84%** |
| RPG | 22% | **80%** |
| Racing | 5% | **74%** |
| Shooter | 15% | **74%** |
| Horror | 10% | **61%** |
| Puzzle | 20% | **59%** |
| Visual novel | 6% | **58%** |

*Genre check: take 5 games that share a genre, hide that genre tag from the model, and count how many of its top 20 matches have the genre anyway.* About **3× better than random**.

**Weak spot:** 71% of games with fewer than 10 tags were never recommended (vs 20% of other games), and 41% of games with few reviews (vs 11%).

---

## 6. Why we chose KNN

Our goal is surfacing games few people have played, so the model has to work **without player history**.

| Model | What it needs | Brand-new / tiny games? | Explains "why"? | Training |
|---|---|---|---|---|
| **KNN on tags (ours)** | Only each game's tags | Yes, from day one | Yes: shared tags | None |
| Collaborative filtering | Lots of players' history | No: needs players first | Hard | Yes |
| Logistic regression, decision tree, random forest | Labeled yes/no answers | Only with labels | Partly | Yes; answers yes/no, not "most alike" |
| Neural network | Lots of data and computing | Not with 1,614 games | Hard (black box) | Heavy |

![Why KNN](images/08-why-knn.png)

---

## 7. Strengths and weaknesses

**Strengths**
- **Finds niche games from day one.** Why: it only needs tags, not player history.
- **Explains its picks.** Why: the shared tags are the reason ("souls-like, dark fantasy").
- **Fast to update.** Why: no training, so new games are added in seconds.
- **About 3× better than random at matching genre** (see section 5).

**Weaknesses**
- **Only as good as the tags.** Why: few or vague tags mean low scores → the 71% weak spot.
- **Averaging can bury a perfect fit for one pick.** Why: ENDER LILIES is Hollow Knight's best match (0.43) but only 6th overall.
- **Doesn't learn taste.** Why: it never sees what players click, keep, or finish.
- **A data bug hurts small games.** Why: when tags, genres, and features were combined, they were joined with spaces instead of commas, creating "glued" junk tags (e.g. `remote play on tv souls-like dark fantasy lore-rich`) that can't match anything.

![Strengths and weaknesses](images/09-strengths-weaknesses.png)

---

## 8. How to improve it

1. **Fix the glued tags.** Join with commas in data prep, or set `min_df=2` in the model. *Tested: 71% → 54%, genre check slightly better.*
2. **Score by best match, not just the average**, so a game that fits one pick perfectly stays in the list.
3. **Add tags from gameplay footage (CLIP)**, giving small games more tags.
4. **Learn from player feedback** (approve / reject clicks) once there's enough data.

![How to improve](images/10-how-to-improve.png)

---

## Editing this page

- **Text:** edit this file (`docs/model/README.md`) directly. It's plain Markdown, so GitHub's pencil icon works too.
- **Pictures:** they're exported from the Figma file *Lodestone - How KNN Compares Games* (ask Xavier for edit access). Change a frame there, then re-export it: select the frame → **Export** → **PNG 1x**, and replace the file with the same name in `docs/model/images/`.
- **Numbers:** after the data or model changes, run `python model/evaluate.py` and update sections 5 and 7.
- **Map:** `images/game-map.png` comes from the interactive model explainer page.
