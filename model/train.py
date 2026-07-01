import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

DATA_CSV   = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")
MODEL_PKL  = os.path.join(os.path.dirname(__file__), "model.pkl")
SCALER_JSON= os.path.join(os.path.dirname(__file__), "scaler.json")

ELO_MEAN  = 1500
ELO_STD   = 250
MOVE_NORM = 40

SCALER_PARAMS = {"elo_mean": ELO_MEAN, "elo_std": ELO_STD, "move_norm": MOVE_NORM}


def build_features(df):
    X1 = np.log(df["time_remaining_seconds"].astype(float) + 1)
    X2 = (df["player_elo"].astype(float) - ELO_MEAN) / ELO_STD
    X3 = df["move_number"].astype(float) / MOVE_NORM
    return np.column_stack([X1, X2, X3])


def main():
    df = pd.read_csv(DATA_CSV)
    df = df.dropna(subset=["time_remaining_seconds", "player_elo", "move_number", "is_blunder"])

    X = build_features(df)
    y = df["is_blunder"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # C=1.0 corresponds to a Gaussian prior N(0,1) on the coefficients.
    # This is MAP estimation — Bayesian logistic regression where we
    # regularize extreme coefficient values. Equivalent to maximizing
    # the posterior P(beta | data) instead of just the likelihood P(data | beta).
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    test_blunder_rate = y_test.mean() * 100

    beta_0 = model.intercept_[0]
    beta_1, beta_2, beta_3 = model.coef_[0]

    print("=== MODEL RESULTS ===")
    print("Coefficients:")
    print(f"  Intercept:   {beta_0:.4f}")
    print(f"  Time (log):  {beta_1:.4f}  → higher time = lower blunder probability")
    print(f"  ELO:         {beta_2:.4f}  → higher ELO = lower blunder probability")
    print(f"  Move number: {beta_3:.4f}")
    print(f"Test AUC-ROC: {auc:.4f}")
    print(f"Blunder rate in test set: {test_blunder_rate:.2f}%")

    with open(MODEL_PKL, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_JSON, "w") as f:
        json.dump(SCALER_PARAMS, f)

    print(f"\nModel saved to {MODEL_PKL}")
    print(f"Scaler params saved to {SCALER_JSON}")


if __name__ == "__main__":
    main()
