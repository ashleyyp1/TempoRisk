# The Blunder Clock

The Blunder Clock is a small machine-learning web app that estimates how likely
a chess player is to blunder based on clock pressure, rating, and move number.
It combines a reproducible Lichess data pipeline, a trained logistic regression
model, model evaluation plots, and an interactive Flask frontend.

## Screenshots

![Interactive blunder calculator](docs/screenshots/home.png)

![Player profile explorer](docs/screenshots/profile.png)

![Model results page](docs/screenshots/model.png)

## What It Predicts

Each analyzed move is treated as a binary outcome:

- `1`: blunder, defined as centipawn loss greater than 150
- `0`: not a blunder

The model predicts `P(blunder)` from three features:

- seconds remaining on the clock, transformed as `log(time + 1)`
- player ELO, standardized with mean `1500` and standard deviation `250`
- move number, normalized by `40`

The current checked-in dataset contains:

- 80,643 qualifying move rows
- 12,322 blunders
- 15.3% overall blunder rate
- 1,497 unique game IDs after filtering
- ELO range from 789 to 2752
- 46 seed players fetched from Lichess, with opponent moves included in the
  parsed dataset

## App Features

- Interactive calculator for blunder probability by time, ELO, and move number
- Searchable player profiles with under-30-second and over-30-second blunder
  rates
- Model results page with coefficients, AUC, scenario grid, and evaluation
  plots
- Cached raw Lichess data plus scripts to rebuild the dataset and model

## Project Structure

```text
data/fetch_data.py   -> downloads Lichess games and ELO ratings
data/parse_games.py  -> converts raw games into a per-move CSV
model/train.py       -> trains the logistic regression model
model/evaluate.py    -> generates model and dataset plots
app.py               -> Flask routes, API endpoints, and model serving
templates/           -> Flask HTML templates
static/              -> CSS and client-side JavaScript
tests/               -> focused regression tests
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the checked-in app with the existing dataset and model:

```bash
python app.py
```

Open http://localhost:5000.

To rebuild everything from raw data:

```bash
python data/fetch_data.py
python data/parse_games.py
python model/train.py
python model/evaluate.py
python app.py
```

`fetch_data.py` calls the Lichess API and may take a while because it respects
rate limits and caches downloaded games under `data/raw/`.

## Testing

Run the lightweight test suite with the standard library:

```bash
python -m unittest discover -s tests
```

The tests cover the probability helper, `/predict`, `/stats`, and the parser's
blunder-labeling logic.

## Model Notes

The model is a logistic regression classifier trained with scikit-learn. Each
move is a Bernoulli trial with unknown probability `p`; logistic regression
models that probability as a sigmoid of the input features. The model uses L2
regularization with `C=1.0`, which can be interpreted as MAP estimation under a
Gaussian prior on the coefficients.

## Limitations

- The model does not inspect the board position directly; it only uses time,
  ELO, and move number.
- A centipawn-loss threshold is a useful simplification, but it is not a perfect
  definition of practical chess mistakes.
- Lichess engine evaluations and clocks can be missing or noisy, so the parser
  filters incomplete rows.
- Opponent moves are included in the dataset, so the 46 seed users are not the
  same thing as the total number of usernames in the CSV.
- The model results page reports an AUC over the full checked-in dataset for
  display, while `model/train.py` reports a held-out test AUC during training.
