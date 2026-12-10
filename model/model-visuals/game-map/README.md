# Interactive game map

A searchable map of all 1,614 games in `data/cleaned_games.csv`.
Search or click a game to see its nearest games: the same results `model/knn_model.py`
returns when a player picks only that one game, with their match scores and shared tags.

| file | what it is |
|---|---|
| `index.html` | the page (plain HTML + JavaScript, no build step) |
| `data.json` | map positions, tags, and each game's 20 nearest games |
| `build_map_data.py` | remakes `data.json` from the csv and the model |

## Open it

From the repo folder:

    python -m http.server 8000

Then open http://localhost:8000/model/model-visuals/game-map/ in your browser.
Stop the server with Ctrl+C when you're done.

Double-clicking `index.html` won't work: browsers block it from loading `data.json` off your disk,
so it needs the small local server above.

## Update it

After `data/cleaned_games.csv` or `model/knn_model.py` changes:

    python model/model-visuals/game-map/build_map_data.py

Then commit the new `data.json`.

## How to read it

- **Scores** are cosine similarity from the model, from 0 (no shared tags) to 1 (identical).
- **Green tags** in the list are the ones a neighbor shares with the selected game.
- **The map** squeezes each game's ~2,700 tag numbers into 2 so it can be drawn (t-SNE).
  Only nearness means something. A true neighbor can land a bit farther away on the map,
  but the list always uses the full numbers.
- See `../model-description.md` for how the model works step by step.
