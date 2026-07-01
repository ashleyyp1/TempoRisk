import os
import json
import csv

RAW_DIR     = os.path.join(os.path.dirname(__file__), "raw")
DATASET_CSV = os.path.join(os.path.dirname(__file__), "dataset.csv")
ELO_FILE    = os.path.join(RAW_DIR, "_user_elos.json")

FIELDNAMES = [
    "game_id", "username", "player_elo", "move_number",
    "time_remaining_seconds", "time_spent_seconds",
    "centipawn_loss", "is_blunder", "color", "is_personal",
]

# Load fallback ELOs from fetch phase (used when game JSON lacks ratings)
try:
    with open(ELO_FILE) as f:
        FALLBACK_ELOS: dict = json.load(f)
except FileNotFoundError:
    FALLBACK_ELOS = {}


def eval_to_cp(entry: dict | None) -> float | None:
    """Convert an analysis entry to centipawns from White's perspective.
    Mate scores map to ±10000 cp.
    """
    if entry is None:
        return None
    if "eval" in entry:
        return float(entry["eval"])
    if "mate" in entry:
        m = entry["mate"]
        return 10000.0 if m > 0 else -10000.0
    return None


def parse_game(game: dict) -> list[dict]:
    game_id = game.get("id", "unknown")
    moves   = game.get("moves", "").split()
    clocks  = game.get("clocks", [])     # centiseconds per ply
    analysis= game.get("analysis", [])   # {"eval": N} or {"mate": N} per ply

    if not moves or not clocks:
        return []

    players_block = game.get("players", {})
    white_info    = players_block.get("white", {})
    black_info    = players_block.get("black", {})

    white_user = (white_info.get("user") or {}).get("name", "")
    black_user = (black_info.get("user") or {}).get("name", "")
    white_elo  = white_info.get("rating") or FALLBACK_ELOS.get(white_user)
    black_elo  = black_info.get("rating") or FALLBACK_ELOS.get(black_user)

    rows = []
    n_plies = min(len(moves), len(clocks))

    for ply_idx in range(n_plies):
        move_number = ply_idx // 2 + 1
        color_idx   = ply_idx % 2          # 0=white, 1=black
        color_name  = "white" if color_idx == 0 else "black"
        username    = white_user if color_idx == 0 else black_user
        player_elo  = white_elo  if color_idx == 0 else black_elo

        if player_elo is None:
            continue

        # Filter: first 5 moves (theory)
        if move_number <= 5:
            continue

        # Clocks are in centiseconds → convert to seconds
        time_remaining = clocks[ply_idx] / 100.0

        # Filter: time > 180s
        if time_remaining > 180:
            continue

        # Eval for this ply and the previous ply
        ev_now  = eval_to_cp(analysis[ply_idx]     if ply_idx < len(analysis) else None)
        ev_prev = eval_to_cp(analysis[ply_idx - 1] if ply_idx > 0 and (ply_idx - 1) < len(analysis) else None)

        # Filter: eval missing for either this ply or the previous
        if ev_now is None or ev_prev is None:
            continue

        # Centipawn loss — eval is always from White's perspective
        if color_idx == 0:    # White moved: losing = eval fell
            delta = ev_prev - ev_now
        else:                  # Black moved: losing = eval rose (better for White)
            delta = ev_now - ev_prev
        cp_loss = max(0.0, delta)

        # Time spent (previous clock for same color)
        prev_ply_same_color = ply_idx - 2
        if prev_ply_same_color >= 0 and prev_ply_same_color < len(clocks):
            time_spent = (clocks[prev_ply_same_color] - clocks[ply_idx]) / 100.0
            if time_spent < 0:
                time_spent = None  # clock anomaly
        else:
            time_spent = None

        rows.append({
            "game_id":                game_id,
            "username":               username,
            "player_elo":             int(player_elo),
            "move_number":            move_number,
            "time_remaining_seconds": round(time_remaining, 2),
            "time_spent_seconds":     round(time_spent, 2) if time_spent is not None else "",
            "centipawn_loss":         round(cp_loss, 1),
            "is_blunder":             1 if cp_loss > 150 else 0,
            "color":                  color_name,
            "is_personal":            1 if username.lower() == "totoro2020" else 0,
        })

    return rows


def main() -> None:
    all_rows   = []
    games_seen = 0

    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.endswith(".ndjson"):
            continue
        path = os.path.join(RAW_DIR, fname)
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    game = json.loads(line)
                except json.JSONDecodeError:
                    continue
                games_seen += 1
                all_rows.extend(parse_game(game))

    with open(DATASET_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    total_moves    = len(all_rows)
    total_blunders = sum(r["is_blunder"] for r in all_rows)
    blunder_rate   = total_blunders / total_moves * 100 if total_moves else 0

    elos    = [r["player_elo"] for r in all_rows]
    elo_min = min(elos) if elos else 0
    elo_max = max(elos) if elos else 0

    personal_rows    = [r for r in all_rows if r["is_personal"] == 1]
    personal_blunders= sum(r["is_blunder"] for r in personal_rows)
    personal_rate    = personal_blunders / len(personal_rows) * 100 if personal_rows else 0

    print(f"Total moves: {total_moves}")
    print(f"Total blunders: {total_blunders}")
    print(f"Blunder rate: {blunder_rate:.1f}%")
    print(f"Games parsed: {games_seen}")
    print(f"ELO range: {elo_min} - {elo_max}")
    print(f"totoro2020 moves: {len(personal_rows)}")
    print(f"totoro2020 blunder rate: {personal_rate:.1f}%")
    print(f"\nDataset saved to {DATASET_CSV}")


if __name__ == "__main__":
    main()
