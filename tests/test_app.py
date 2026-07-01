import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app as blunder_app
from data.parse_games import parse_game


SCALER = {"elo_mean": 1500, "elo_std": 250, "move_norm": 40}


class DummyModel:
    def predict_proba(self, X):
        assert X.shape == (1, 3)
        return np.array([[0.8, 0.2]])


class BlunderClockTests(unittest.TestCase):
    def test_compute_prob_returns_probability(self):
        prob = blunder_app.compute_prob(30, 1500, 20, DummyModel(), SCALER)

        self.assertGreaterEqual(prob, 0)
        self.assertLessEqual(prob, 1)
        self.assertEqual(prob, 0.2)

    def test_predict_route_returns_probability_payload(self):
        client = blunder_app.app.test_client()

        with patch.object(blunder_app, "get_model", return_value=(DummyModel(), SCALER)):
            response = client.get("/predict?time_remaining=30&elo=1500&move_number=20")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["probability"], 0.2)
        self.assertEqual(payload["percent"], "20.0%")
        self.assertEqual(payload["risk_level"], "medium")
        self.assertIn("1500-rated player", payload["interpretation"])

    def test_stats_route_uses_dynamic_player_count(self):
        client = blunder_app.app.test_client()
        response = client.get("/stats")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["players_analyzed"], len(blunder_app._load_user_elos()))
        self.assertGreater(payload["total_moves"], 0)
        self.assertGreater(payload["games_analyzed"], 0)

    def test_parse_game_labels_large_centipawn_loss_as_blunder(self):
        game = {
            "id": "unit-test-game",
            "moves": " ".join(f"m{i}" for i in range(12)),
            "clocks": [17000 - i * 500 for i in range(12)],
            "analysis": [{"eval": 0} for _ in range(12)],
            "players": {
                "white": {"user": {"name": "WhitePlayer"}, "rating": 1600},
                "black": {"user": {"name": "BlackPlayer"}, "rating": 1500},
            },
        }
        game["analysis"][9] = {"eval": 200}
        game["analysis"][10] = {"eval": 0}

        rows = parse_game(game)
        blunder_row = next(
            row for row in rows
            if row["move_number"] == 6 and row["color"] == "white"
        )

        self.assertEqual(blunder_row["centipawn_loss"], 200.0)
        self.assertEqual(blunder_row["is_blunder"], 1)
        self.assertEqual(blunder_row["username"], "WhitePlayer")


if __name__ == "__main__":
    unittest.main()
