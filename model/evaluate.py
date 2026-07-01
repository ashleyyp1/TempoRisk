import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_DIR   = os.path.dirname(__file__)
MODEL_PKL   = os.path.join(MODEL_DIR, "model.pkl")
SCALER_JSON = os.path.join(MODEL_DIR, "scaler.json")
DATA_CSV    = os.path.join(MODEL_DIR, "..", "data", "dataset.csv")
PLOTS_DIR   = os.path.join(MODEL_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("model/plots/dataset_figures", exist_ok=True)
DATASET_FIGS_DIR = "model/plots/dataset_figures"

BG_COLOR   = "#2c2a27"
CARD_COLOR = "#1e1c19"
GREEN      = "#81b64c"
GOLD       = "#c9a227"
WHITE      = "#e0d9c8"
RED        = "#e05c4b"
YELLOW     = "#c9a227"


def load_artifacts():
    with open(MODEL_PKL, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_JSON) as f:
        scaler = json.load(f)
    return model, scaler


def make_features(time_remaining, elo, move_number, scaler):
    t = np.atleast_1d(np.array(time_remaining, dtype=float))
    n = t.shape[0]
    X1 = np.log(t + 1)
    X2 = np.full(n, (float(elo)         - scaler["elo_mean"]) / scaler["elo_std"])
    X3 = np.full(n,  float(move_number) / scaler["move_norm"])
    return np.column_stack([X1, X2, X3])


def predict_prob(model, scaler, time_remaining, elo, move_number):
    X = make_features(time_remaining, elo, move_number, scaler)
    return model.predict_proba(X)[:, 1]


def dark_fig(figsize=(8, 5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.tick_params(colors=WHITE)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    return fig, ax


def plot_blunder_curve(model, scaler, baseline_rate):
    times = np.arange(1, 181)
    probs = predict_prob(model, scaler, times, 1500, 20)

    fig, ax = dark_fig()
    ax.plot(times, probs * 100, color=GREEN, linewidth=2.5, label="Blunder probability")
    ax.axvline(30, color=RED, linestyle="--", linewidth=1.5, label="30s threshold")
    ax.axhline(baseline_rate * 100, color="#888888", linestyle="--",
               linewidth=1.2, label="Baseline blunder rate")

    ax.set_title("Blunder Probability vs Time Remaining", fontsize=14, pad=12)
    ax.set_xlabel("Time Remaining (seconds)")
    ax.set_ylabel("Blunder Probability (%)")
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 60)
    ax.legend(facecolor=CARD_COLOR, labelcolor=WHITE, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "blunder_curve.png"), dpi=120, facecolor=BG_COLOR)
    plt.close(fig)
    print("Saved blunder_curve.png")


def plot_elo_comparison(model, scaler):
    times = np.arange(1, 181)
    configs = [
        (1200, RED,    "ELO 1200"),
        (1600, YELLOW, "ELO 1600"),
        (2200, GREEN,  "ELO 2200"),
    ]
    fig, ax = dark_fig()
    for elo, color, label in configs:
        probs = predict_prob(model, scaler, times, elo, 20)
        ax.plot(times, probs * 100, color=color, linewidth=2.5, label=label)

    ax.set_title("Effect of ELO on Blunder Probability Under Time Pressure", fontsize=13, pad=12)
    ax.set_xlabel("Time Remaining (seconds)")
    ax.set_ylabel("Blunder Probability (%)")
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 60)
    ax.legend(facecolor=CARD_COLOR, labelcolor=WHITE, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "elo_comparison.png"), dpi=120, facecolor=BG_COLOR)
    plt.close(fig)
    print("Saved elo_comparison.png")


def plot_calibration(model, scaler, df):
    X1 = np.log(df["time_remaining_seconds"].astype(float) + 1)
    X2 = (df["player_elo"].astype(float) - scaler["elo_mean"]) / scaler["elo_std"]
    X3 = df["move_number"].astype(float) / scaler["move_norm"]
    X  = np.column_stack([X1, X2, X3])
    y  = df["is_blunder"].astype(int).values
    y_prob = model.predict_proba(X)[:, 1]

    bins = np.linspace(0, 1, 11)
    bin_idx     = np.digitize(y_prob, bins) - 1
    bin_idx     = np.clip(bin_idx, 0, 9)
    mean_pred   = []
    actual_rate = []
    for b in range(10):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        mean_pred.append(y_prob[mask].mean())
        actual_rate.append(y[mask].mean())

    fig, ax = dark_fig()
    ax.scatter(mean_pred, actual_rate, color=GREEN, s=80, zorder=3, label="Calibration buckets")
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.5, label="Perfect calibration")

    ax.set_title("Model Calibration", fontsize=14, pad=12)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Actual Blunder Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(facecolor=CARD_COLOR, labelcolor=WHITE, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "calibration.png"), dpi=120, facecolor=BG_COLOR)
    plt.close(fig)
    print("Saved calibration.png")


def plot_elo_distribution(df):
    # One ELO value per unique (username, player_elo) pair to avoid counting
    # every move — we want the distribution of players, not moves.
    player_elos = (
        df.groupby("username")["player_elo"]
        .median()
        .astype(int)
        .values
    )

    bins = np.arange(600, 2900, 200)

    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    # Color each bar by ELO group
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        count  = ((player_elos >= lo) & (player_elos < hi)).sum()
        mid    = (lo + hi) / 2
        if mid >= 2000:
            color = "#e05c4b"   # High ELO — red
        elif mid >= 1500:
            color = "#c9a227"   # Mid ELO  — yellow
        else:
            color = "#81b64c"   # Low ELO  — green
        ax.bar(lo, count, width=200, align="edge", color=color, edgecolor="#1a1a2e", linewidth=0.8)

    ax.axvline(1500, color="white", linestyle="--", linewidth=1.4, label="Mid threshold")
    ax.axvline(2000, color="#aaaaaa", linestyle="--", linewidth=1.4, label="High threshold")

    ax.set_title("ELO Distribution — Stanford Chess Club Dataset", fontsize=13, pad=12, color="white")
    ax.set_xlabel("ELO Rating")
    ax.set_ylabel("Number of Players")
    ax.set_xlim(600, 2800)
    ax.set_xticks(bins)
    ax.legend(facecolor="#16213e", labelcolor="white", framealpha=0.9)

    fig.tight_layout()
    out = os.path.join(DATASET_FIGS_DIR, "elo_distribution.png")
    fig.savefig(out, dpi=120, facecolor="#1a1a2e")
    plt.close(fig)
    print("Saved elo_distribution.png to model/plots/dataset_figures/")


def plot_blunder_by_bucket(df):
    buckets = [
        ("0–10s",    0,   10),
        ("10–20s",  10,   20),
        ("20–30s",  20,   30),
        ("30–60s",  30,   60),
        ("60–120s", 60,  120),
        ("120–180s",120,  180),
    ]

    labels, rates, counts, colors = [], [], [], []
    for label, lo, hi in buckets:
        mask  = (df["time_remaining_seconds"] >= lo) & (df["time_remaining_seconds"] < hi)
        group = df[mask]
        labels.append(label)
        rates.append(group["is_blunder"].mean() * 100 if len(group) > 0 else 0)
        counts.append(len(group))
        colors.append("#e05c4b" if hi <= 30 else "#81b64c")

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    bars = ax.bar(labels, rates, color=colors, edgecolor="#1a1a2e", linewidth=0.8, width=0.6)

    # n= labels above each bar
    for bar, n, rate in zip(bars, counts, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.5,
            f"n={n:,}",
            ha="center", va="bottom",
            fontsize=9, color="white",
        )

    ax.axhline(15.3, color="#888888", linestyle="--", linewidth=1.3, label="Overall average (15.3%)")

    ax.set_title("Blunder Rate by Time Remaining", fontsize=13, pad=12, color="white")
    ax.set_xlabel("Time Bucket")
    ax.set_ylabel("Blunder Rate (%)")
    ax.set_ylim(0, 40)
    ax.legend(facecolor="#16213e", labelcolor="white", framealpha=0.9)

    fig.tight_layout()
    out = os.path.join(DATASET_FIGS_DIR, "blunder_by_bucket.png")
    fig.savefig(out, dpi=120, facecolor="#1a1a2e")
    plt.close(fig)
    print("Saved blunder_by_bucket.png to model/plots/dataset_figures/")


def plot_dataset_summary_table():
    rows = [
        ["Games fetched",        "10,226"],
        ["Qualifying moves",     "80,643"],
        ["Blunders detected",    "12,322"],
        ["Overall blunder rate", "15.3%"],
        ["ELO range",            "789 – 2,752"],
        ["Players",              "46"],
    ]

    fig, ax = plt.subplots(figsize=(6, 3), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.axis("off")

    col_labels = ["Stat", "Value"]
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="left",
        loc="center",
        colWidths=[0.6, 0.35],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.6)

    # Style every cell
    for (row_idx, col_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444466")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#0f3460")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#16213e")
            cell.set_text_props(color="white")

    ax.set_title("Dataset Summary", fontsize=13, pad=14, color="white")
    fig.patch.set_facecolor("#1a1a2e")

    fig.tight_layout()
    out = os.path.join(DATASET_FIGS_DIR, "dataset_summary_table.png")
    fig.savefig(out, dpi=120, facecolor="#1a1a2e")
    plt.close(fig)
    print("Saved dataset_summary_table.png to model/plots/dataset_figures/")


def main():
    model, scaler = load_artifacts()
    df = pd.read_csv(DATA_CSV).dropna(
        subset=["time_remaining_seconds", "player_elo", "move_number", "is_blunder"]
    )
    baseline_rate = df["is_blunder"].mean()

    plot_blunder_curve(model, scaler, baseline_rate)
    plot_elo_comparison(model, scaler)
    plot_calibration(model, scaler, df)
    plot_elo_distribution(df)
    plot_blunder_by_bucket(df)
    plot_dataset_summary_table()

    def pct(t, e, m):
        return predict_prob(model, scaler, [t], e, m)[0] * 100

    p10_1500  = pct(10,  1500, 20)
    p60_1500  = pct(60,  1500, 20)
    p10_1200  = pct(10,  1200, 20)
    p10_2200  = pct(10,  2200, 20)
    gap       = p10_1200 - p10_2200

    print("\n=== KEY FINDINGS ===")
    print(f"Blunder probability at 10s remaining (ELO 1500): {p10_1500:.1f}%")
    print(f"Blunder probability at 60s remaining (ELO 1500): {p60_1500:.1f}%")
    print(f"Blunder probability at 10s remaining (ELO 1200): {p10_1200:.1f}%")
    print(f"Blunder probability at 10s remaining (ELO 2200): {p10_2200:.1f}%")
    print(f"Gap between ELO 1200 and ELO 2200 at 10 seconds: {gap:.1f}%")


if __name__ == "__main__":
    main()
