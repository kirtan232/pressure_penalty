# The Pressure Penalty

How much does chess skill drop when the clock is running out?

CSC/DSCI 4850 Machine Learning, Fall 2026, Georgia State University.
Kirtan Patel and Shadmaan Akhand.

## What this project does

* We take real blitz and rapid games from the free Lichess database.
* We train a model that guesses a player's rating from how well they play a short stretch of moves.
* We compare how a player plays right before time pressure with how they play under time pressure, in the same game.
* We also train a model that predicts whether a single move will be a big mistake, and we check how much the clock matters.

## Main results

* We used 124,081 games (9 million moves) from August 2026.
* With under 10% of their time left, players are up to 1.66 times more likely to make a big mistake, even after accounting for the position.
* The simple "before vs. under pressure" rating drop is mostly explained by the game getting harder as it goes on. Once we correct for that, the rating drop is small.
* The best rating model (LightGBM) is off by about 314 rating points on average, on players it never saw.
* The mistake model catches about 70% of big mistakes (AUC 0.74).

## How to run it

The easiest way is Google Colab.

* Open `Pressure_Penalty_Colab.ipynb` in Colab.
* Upload `pressure_penalty.zip` when it asks.
* Run all the cells.
* Results are saved to your Google Drive, so a disconnect won't lose them.
* The full run takes about 75 minutes (about 45 for the data and models, and about 30 for the final experiments).

You don't need to download the Lichess data yourself. The code reads it straight from the internet and only keeps the games it needs.

To run it on your own computer instead (Python 3.10 or newer, about 10 GB of free RAM):

```bash
pip install -r requirements.txt
python run_pipeline.py --source https://database.lichess.org/standard/lichess_db_standard_rated_2026-08.pgn.zst --out data --target-games 150000
python -m pp.final --data data
```

* If a later step fails, add `--skip extract` so it doesn't download the games again.
* `--target-games 100000` makes it about twice as fast.

## What's in the folder

* `pp/extract.py` reads the games and saves one row per move.
* `pp/features.py` builds the move windows and the before/under pressure pairs.
* `pp/eda.py` makes the data exploration figures (figures 1 to 6).
* `pp/models.py` trains the first models (figures 7 to 11).
* `pp/curves.py` makes the training and validation loss plots (figure 12).
* `pp/final.py` runs the final experiments (figures 14 to 20).
* `pp/common.py` holds every setting we used in one place.
* `run_pipeline.py` runs everything in order.
* `Pressure_Penalty_Colab.ipynb` is the notebook with all of our results.

## Definitions we used

* Games: rated blitz or rapid, both players rated 800 to 2399, at least 20 moves, with clock times and computer evaluations on every move.
* Time pressure: less than 10% of the starting time left before the move.
* Big mistake: a move that loses at least 100 centipawns (one pawn).
* Opening: the first 10 moves. Endgame: few pieces left. Everything else is middlegame.
* Split: 70% train, 15% validation, 15% test, split by player, so the models are always tested on players they've never seen.

## Limitations

* Only about 6% of Lichess games have computer evaluations, so our games are not a perfect sample of all games.
* Clock times are rounded to whole seconds.
* Players who never get into time trouble aren't in the pressure comparison.
* Lichess uses Glicko-2 ratings, not Elo.

## Data

Lichess Open Database (https://database.lichess.org), free to use (CC0).
