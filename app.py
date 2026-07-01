import os
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory

app = Flask(__name__)

BASE_DIR    = os.path.dirname(__file__)
MODEL_PKL   = os.path.join(BASE_DIR, "model", "model.pkl")
SCALER_JSON = os.path.join(BASE_DIR, "model", "scaler.json")
DATA_CSV    = os.path.join(BASE_DIR, "data", "dataset.csv")

_model  = None
_scaler = None
_df     = None


def get_model():
    global _model, _scaler
    if _model is None:
        with open(MODEL_PKL, "rb") as f:
            _model = pickle.load(f)
        with open(SCALER_JSON) as f:
            _scaler = json.load(f)
    return _model, _scaler


def get_df():
    global _df
    if _df is None:
        _df = pd.read_csv(DATA_CSV)
    return _df


def compute_prob(time_remaining, elo, move_number, model, scaler):
    X1 = np.log(float(time_remaining) + 1)
    X2 = (float(elo) - scaler["elo_mean"]) / scaler["elo_std"]
    X3 = float(move_number) / scaler["move_norm"]
    X  = np.array([[X1, X2, X3]])
    return float(model.predict_proba(X)[0, 1])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/profile")
def profile():
    return render_template("profile.html")


@app.route("/results")
def results():
    return render_template("model.html")


ELO_FILE = os.path.join(os.path.dirname(__file__), "data", "raw", "_user_elos.json")

def _load_user_elos():
    try:
        with open(ELO_FILE) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def _players_analyzed_count():
    elos = _load_user_elos()
    if elos:
        return len(elos)
    df = get_df()
    return int(df["username"].nunique())

def _elo_group(elo):
    if elo >= 2000: return "High ELO"
    if elo >= 1500: return "Mid ELO"
    return "Low ELO"


@app.route("/users")
def users():
    elos = _load_user_elos()
    result = sorted(
        [{"username": u, "elo": e, "elo_group": _elo_group(e)} for u, e in elos.items()],
        key=lambda x: x["elo"], reverse=True
    )
    return jsonify(result)


@app.route("/user_stats/<username>")
def user_stats(username):
    df          = get_df()
    global_rate = df["is_blunder"].mean() if len(df) > 0 else 0

    # case-insensitive match
    mask = df["username"].str.lower() == username.lower()
    rows = df[mask]

    if len(rows) == 0:
        return jsonify({"error": f"No data found for {username}"}), 404

    # resolve the canonical casing from the data
    canonical = rows["username"].iloc[0]
    elos      = _load_user_elos()
    elo       = elos.get(canonical) or elos.get(username) or int(rows["player_elo"].median())

    rate        = rows["is_blunder"].mean()
    under30     = rows[rows["time_remaining_seconds"] <= 30]
    over30      = rows[rows["time_remaining_seconds"] > 30]
    rate_u30    = under30["is_blunder"].mean() if len(under30) > 0 else None
    rate_o30    = over30["is_blunder"].mean()  if len(over30)  > 0 else None
    peak_move   = (
        rows.groupby("move_number")["is_blunder"].mean().idxmax()
        if len(rows) > 0 else None
    )

    ref_rate    = rate_u30 if rate_u30 is not None else rate
    diff_pct    = round((ref_rate - global_rate) / global_rate * 100) if global_rate > 0 else 0
    comparison  = (
        f"{canonical} is {abs(diff_pct)}% "
        f"{'more' if diff_pct > 0 else 'less'} likely to blunder "
        f"under time pressure than the dataset average."
    )

    return jsonify({
        "username":               canonical,
        "elo":                    elo,
        "elo_group":              _elo_group(elo),
        "blunder_rate":           round(rate, 4),
        "global_blunder_rate":    round(global_rate, 4),
        "blunder_rate_under_30s": round(rate_u30, 4) if rate_u30 is not None else None,
        "blunder_rate_over_30s":  round(rate_o30, 4) if rate_o30 is not None else None,
        "peak_blunder_move":      int(peak_move) if peak_move is not None else None,
        "total_moves_analyzed":   len(rows),
        "comparison":             comparison,
    })


@app.route("/predict")
def predict():
    try:
        time_remaining = float(request.args.get("time_remaining", 30))
        elo            = float(request.args.get("elo", 1500))
        move_number    = float(request.args.get("move_number", 20))
    except ValueError:
        return jsonify({"error": "Invalid parameters"}), 400

    model, scaler = get_model()
    prob = compute_prob(time_remaining, elo, move_number, model, scaler)
    pct  = round(prob * 100, 1)

    if prob < 0.15:
        risk_level = "low"
        risk_color = "#4caf50"
    elif prob < 0.35:
        risk_level = "medium"
        risk_color = "#f0a500"
    else:
        risk_level = "high"
        risk_color = "#ff4444"

    interpretation = (
        f"At {int(time_remaining)}s remaining, a {int(elo)}-rated player "
        f"has a {pct}% chance of blundering on move {int(move_number)}."
    )

    return jsonify({
        "probability": round(prob, 4),
        "percent":     f"{pct}%",
        "risk_level":  risk_level,
        "risk_color":  risk_color,
        "interpretation": interpretation,
    })


@app.route("/mystats")
def mystats():
    df = get_df()
    personal = df[df["username"].str.lower() == "totoro2020"]
    global_rate = df["is_blunder"].mean() if len(df) > 0 else 0

    if len(personal) == 0:
        return jsonify({"error": "No personal data found"}), 404

    personal_rate      = personal["is_blunder"].mean()
    under30            = personal[personal["time_remaining_seconds"] <= 30]
    over30             = personal[personal["time_remaining_seconds"] > 30]
    rate_under30       = under30["is_blunder"].mean() if len(under30) > 0 else 0
    rate_over30        = over30["is_blunder"].mean()  if len(over30) > 0 else 0
    peak_blunder_move  = (
        personal.groupby("move_number")["is_blunder"].mean().idxmax()
        if len(personal) > 0 else 0
    )

    if global_rate > 0:
        diff_pct = round((rate_under30 - global_rate) / global_rate * 100)
        comparison = (
            f"You are {abs(diff_pct)}% {'more' if diff_pct > 0 else 'less'} likely to blunder "
            f"under time pressure than the average player in this dataset."
        )
    else:
        comparison = "Insufficient data for comparison."

    return jsonify({
        "personal_blunder_rate":    round(personal_rate, 4),
        "global_blunder_rate":      round(global_rate, 4),
        "blunder_rate_under_30s":   round(rate_under30, 4),
        "blunder_rate_over_30s":    round(rate_over30, 4),
        "peak_blunder_move":        int(peak_blunder_move),
        "total_moves_analyzed":     len(personal),
        "comparison":               comparison,
    })


@app.route("/stats")
def stats():
    df = get_df()
    elos = df["player_elo"].dropna()
    return jsonify({
        "total_moves":     len(df),
        "total_blunders":  int(df["is_blunder"].sum()),
        "blunder_rate":    round(df["is_blunder"].mean(), 4),
        "games_analyzed":  int(df["game_id"].nunique()),
        "elo_range":       f"{int(elos.min())} - {int(elos.max())}",
        "players_analyzed": _players_analyzed_count(),
    })


@app.route("/model_info")
def model_info():
    model, scaler = get_model()
    df = get_df()

    intercept              = float(model.intercept_[0])
    beta_time, beta_elo, beta_move = [float(c) for c in model.coef_[0]]

    # AUC on full dataset
    from sklearn.metrics import roc_auc_score
    import numpy as np
    df_clean = df.dropna(subset=["time_remaining_seconds", "player_elo", "move_number", "is_blunder"])
    X1 = np.log(df_clean["time_remaining_seconds"].astype(float) + 1)
    X2 = (df_clean["player_elo"].astype(float) - scaler["elo_mean"]) / scaler["elo_std"]
    X3 = df_clean["move_number"].astype(float) / scaler["move_norm"]
    X  = np.column_stack([X1, X2, X3])
    y  = df_clean["is_blunder"].astype(int).values
    auc = float(roc_auc_score(y, model.predict_proba(X)[:, 1]))

    # Scenario grid: rows=time, cols=elo
    times = [5, 15, 30, 60, 120]
    elos  = [1200, 1500, 1800, 2200]
    grid  = []
    for t in times:
        row = []
        for e in elos:
            x1 = np.log(t + 1)
            x2 = (e - scaler["elo_mean"]) / scaler["elo_std"]
            x3 = 20 / scaler["move_norm"]
            prob = float(model.predict_proba([[x1, x2, x3]])[0, 1])
            row.append(round(prob * 100, 1))
        grid.append({"time": t, "probs": row})

    return jsonify({
        "intercept":  round(intercept, 4),
        "coef_time":  round(beta_time, 4),
        "coef_elo":   round(beta_elo, 4),
        "coef_move":  round(beta_move, 4),
        "auc":        round(auc, 4),
        "n_moves":    len(df_clean),
        "blunder_rate": round(float(df_clean["is_blunder"].mean()), 4),
        "elo_labels": elos,
        "scenario_grid": grid,
    })


@app.route("/plots/<filename>")
def plots(filename):
    return send_from_directory(os.path.join(BASE_DIR, "model", "plots"), filename)


if __name__ == "__main__":
    print("Starting The Blunder Clock on http://localhost:5000")
    app.run(debug=True, port=5000)
