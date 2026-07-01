import os
import time
import json
import requests

USERNAMES = [
    "Poarthan",
    "brickmaniel",
    "Cake4719",
    "victorwu",
    "tg2004",
    "crunchy_roll",
    "Henry93846",
    "szachciciel",
    "GuacMoney",
    "jayelm",
    "mxstybleu",
    "colerobins3",
    "literallyathrowaway",
    "semidef",
    "fedal-OTP",
    "TinyFluffyRabbit",
    "languagegamer",
    "PenguinBlue",
    "cuniculi",
    "squill",
    "aviral1999",
    "ILLSTVLLN",
    "TheKermit",
    "Ducati09",
    "jgreenberg98",
    "andyshih12",
    "smKarlton",
    "K_A_L_E",
    "acsu",
    "KingSaccc",
    "richmond2208",
    "mmolodyk",
    "rainbowhippograce",
    "om-nom",
    "kuraitenshei",
    "michael2402",
    "ffl0",
    "STL_Tiglon",
    "King_Stormer",
    "yaper1999",
    "evanbaldonado",
    "wyatt176",
    "rpelayo",
    "JustAverageSkill",
    "stalyansky",
    "totoro2020",
]

RAW_DIR  = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(RAW_DIR, exist_ok=True)

GAMES_API = "https://lichess.org/api/games/user/{username}"
USER_API  = "https://lichess.org/api/user/{username}"
HEADERS   = {"Accept": "application/x-ndjson"}

# Populated by lookup_elo(); consumed by fetch_user() as fallback
USER_ELOS: dict[str, int] = {}


def elo_group(elo: int) -> str:
    if elo >= 2000:
        return "High ELO"
    if elo >= 1500:
        return "Mid ELO"
    return "Low ELO"


def lookup_elo(username: str) -> int | None:
    """Return blitz ELO (fallback: rapid) from the Lichess user profile, or None."""
    while True:
        resp = requests.get(USER_API.format(username=username), timeout=30)
        if resp.status_code == 429:
            time.sleep(2)
            continue
        if resp.status_code in (404, 410):
            return None
        resp.raise_for_status()
        break

    try:
        data  = resp.json()
    except json.JSONDecodeError:
        return None

    if data.get("disabled") or data.get("closed"):
        return None

    perfs = data.get("perfs", {})
    blitz = perfs.get("blitz", {}).get("rating")
    if blitz:
        return int(blitz)
    rapid = perfs.get("rapid", {}).get("rating")
    if rapid:
        return int(rapid)
    return None


def fetch_perf(username: str, perf_type: str, max_games: int) -> list[str]:
    """Fetch up to max_games of one perfType, using a per-perf cache file.
    Returns list of raw JSON lines."""
    cache_path = os.path.join(RAW_DIR, f"{username}.{perf_type}.ndjson")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
        print(f"    [{perf_type}] cached {len(lines)} games")
        return lines

    url    = GAMES_API.format(username=username)
    params = {
        "max":      max_games,
        "perfType": perf_type,
        "clocks":   "true",
        "evals":    "true",
        "literate": "false",
    }

    print(f"    [{perf_type}] fetching...", end=" ", flush=True)
    while True:
        resp = requests.get(url, params=params, headers=HEADERS, stream=True, timeout=(10, 300))
        if resp.status_code == 429:
            print("rate-limited, sleeping 2s...", end=" ", flush=True)
            time.sleep(2)
            continue
        if resp.status_code in (404, 410):
            print("not found — skipping")
            return []
        resp.raise_for_status()
        break

    lines = []
    for raw_line in resp.iter_lines():
        if raw_line:
            try:
                json.loads(raw_line)
                lines.append(raw_line if isinstance(raw_line, str) else raw_line.decode())
            except json.JSONDecodeError:
                pass

    with open(cache_path, "w") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")

    print(f"got {len(lines)} games")
    return lines


def fetch_user(username: str, max_games: int) -> None:
    """Fetch games and write the combined .ndjson file for this user.
    totoro2020 gets blitz + rapid + classical; everyone else gets blitz only.
    """
    out_path = os.path.join(RAW_DIR, f"{username}.ndjson")

    is_personal = username.lower() == "totoro2020"
    perf_types  = ["blitz", "rapid", "classical"] if is_personal else ["blitz"]

    # Check if all per-perf caches already merged into the main file
    if os.path.exists(out_path) and not is_personal:
        with open(out_path) as f:
            count = sum(1 for line in f if line.strip())
        print(f"  Skipping {username} (cached {count} games)")
        return

    if is_personal:
        print(f"  Fetching {username} (blitz + rapid + classical):")
    else:
        print(f"  Fetching {username}...", end=" ", flush=True)

    all_lines: list[str] = []
    seen_ids: set[str] = set()

    for perf in perf_types:
        lines = fetch_perf(username, perf, max_games)
        for line in lines:
            try:
                game_id = json.loads(line).get("id", "")
            except json.JSONDecodeError:
                game_id = ""
            if game_id and game_id not in seen_ids:
                seen_ids.add(game_id)
                all_lines.append(line)

    with open(out_path, "w") as f:
        f.write("\n".join(all_lines))
        if all_lines:
            f.write("\n")

    if is_personal:
        print(f"  → {username}: {len(all_lines)} games total (combined)")
    else:
        print(f"got {len(all_lines)} games")


def main() -> None:
    print("=== Looking up ELO ratings ===")
    valid_users: list[tuple[str, int, int]] = []   # (username, elo, max_games)

    for username in USERNAMES:
        elo = lookup_elo(username)
        if elo is None:
            print(f"  Skipping {username} — no rating found")
            continue
        group     = elo_group(elo)
        max_games = 500 if username.lower() == "totoro2020" else 300
        USER_ELOS[username] = elo
        print(f"  {username}: ELO {elo} → {group}")
        valid_users.append((username, elo, max_games))

    print(f"\n=== Fetching games for {len(valid_users)} users ===")
    for username, _elo, max_games in valid_users:
        fetch_user(username, max_games)

    # Persist ELO lookup so parse_games.py can use it as fallback
    elo_path = os.path.join(RAW_DIR, "_user_elos.json")
    with open(elo_path, "w") as f:
        json.dump(USER_ELOS, f, indent=2)

    print(f"\nAll users fetched. Raw data saved to data/raw/")
    print(f"ELO lookup saved to {elo_path}")


if __name__ == "__main__":
    main()
