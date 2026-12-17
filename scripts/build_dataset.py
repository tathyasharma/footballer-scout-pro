"""Build centre-back stats from StatsBomb open data (2015/16, Premier League, La Liga, Serie A, Ligue 1).

Downloads every match, counts what each player did *while playing at centre-back*,
and writes one row per player for the whole season and for each half of it.
"""
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
LEAGUES = {2: "Premier League", 11: "La Liga", 12: "Serie A", 7: "Ligue 1"}
SEASON_ID = 27  # 2015/2016
CB_POSITIONS = {3, 4, 5}  # right, central and left centre-back
TACKLE_WON = {"Won", "Success", "Success In Play", "Success Out"}
PERIOD_START = {1: 0, 2: 45, 3: 90, 4: 105}
DEFENSIVE = ["tackles", "tackles_won", "interceptions", "clearances", "blocks"]
COUNTS = DEFENSIVE + ["dribbled_past", "aerials_won", "aerials_lost", "errors",
                      "fouls", "passes", "passes_completed", "progressive_passes"]
session = requests.Session()


def get_json(path):
    for attempt in range(5):
        try:
            response = session.get(f"{BASE}/{path}", timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def clock(text):
    minutes, seconds = text.split(":")[-2:]
    return int(minutes) + float(seconds) / 60


def period_lengths(events):
    """Length of each period in minutes, including stoppage time."""
    ends = {}
    for e in events:
        p = e["period"]
        if p in PERIOD_START:  # ignore penalty shootouts
            ends[p] = max(ends.get(p, 0), e["minute"] + e["second"] / 60 - PERIOD_START[p])
    return ends


def elapsed(period, text, lengths):
    """Real minutes played in the match at a given period and clock reading."""
    before = sum(length for p, length in lengths.items() if p < period)
    return before + min(max(clock(text) - PERIOD_START.get(period, 0), 0), lengths.get(period, 0))


def cb_minutes(lineup_player, lengths):
    total = 0.0
    for stint in lineup_player["positions"]:
        if stint["position_id"] not in CB_POSITIONS:
            continue
        start = elapsed(stint["from_period"], stint["from"], lengths)
        end = (elapsed(stint["to_period"], stint["to"], lengths)
               if stint["to"] else sum(lengths.values()))
        total += max(end - start, 0)
    return total


def count_event(event, row):
    """Add one event to a player's counters."""
    kind = event["type"]["name"]
    if kind == "Duel":
        duel = event["duel"]["type"]["name"]
        if duel == "Tackle":
            row["tackles"] += 1
            if event["duel"].get("outcome", {}).get("name") in TACKLE_WON:
                row["tackles_won"] += 1
        elif duel == "Aerial Lost":
            row["aerials_lost"] += 1
    elif kind == "Interception":
        row["interceptions"] += 1
    elif kind == "Clearance":
        row["clearances"] += 1
    elif kind == "Block":
        row["blocks"] += 1
    elif kind == "Dribbled Past":
        row["dribbled_past"] += 1
    elif kind == "Error":
        row["errors"] += 1
    elif kind == "Foul Committed":
        row["fouls"] += 1
    elif kind == "Pass":
        details = event["pass"]
        row["passes"] += 1
        if details.get("type", {}).get("name") == "Interception":
            row["interceptions"] += 1
        if "outcome" not in details:  # StatsBomb only records an outcome when a pass fails
            row["passes_completed"] += 1
            if details["end_location"][0] - event["location"][0] >= 10:
                row["progressive_passes"] += 1
    # an aerial duel won is flagged on the action that followed it
    for key in ("pass", "clearance", "shot", "miscontrol"):
        if event.get(key, {}).get("aerial_won"):
            row["aerials_won"] += 1


def match_rows(events, lineups):
    """One row per player who played at centre-back in this match."""
    lengths = period_lengths(events)
    rows = {}
    for team in lineups:
        for player in team["lineup"]:
            minutes = cb_minutes(player, lengths)
            if minutes > 0:
                rows[player["player_id"]] = dict(
                    player_id=player["player_id"],
                    player=player.get("player_nickname") or player["player_name"],
                    team=team["team_name"], minutes=minutes, **dict.fromkeys(COUNTS, 0))

    passes = defaultdict(int)
    for e in events:
        if e["type"]["name"] == "Pass":
            passes[e["team"]["name"]] += 1
        player_id = e.get("player", {}).get("id")
        if player_id in rows and e.get("position", {}).get("id") in CB_POSITIONS and e["period"] in PERIOD_START:
            count_event(e, rows[player_id])

    total = sum(passes.values())
    for row in rows.values():
        # Possession adjustment: a team without the ball gets more chances to defend.
        opponent_share = 1 - passes[row["team"]] / total
        for stat in DEFENSIVE:
            row[f"{stat}_adj"] = row[stat] * 0.5 / opponent_share
    return list(rows.values())


def process(match):
    events = get_json(f"events/{match['match_id']}.json")
    lineups = get_json(f"lineups/{match['match_id']}.json")
    rows = match_rows(events, lineups)
    for row in rows:
        row.update(league=match["league"], half=match["half"], match_id=match["match_id"])
    return rows


def main():
    matches = []
    for competition_id, league in LEAGUES.items():
        season = get_json(f"matches/{competition_id}/{SEASON_ID}.json")
        dates = sorted(m["match_date"] for m in season)
        middle = dates[len(dates) // 2]
        for m in season:
            matches.append(dict(match_id=m["match_id"], league=league,
                                half=1 if m["match_date"] < middle else 2))
        print(f"{league}: {len(season)} matches")

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = [row for result in pool.map(process, matches) for row in result]

    df = pd.DataFrame(rows)
    stats = ["minutes"] + COUNTS + [f"{s}_adj" for s in DEFENSIVE]

    def season_totals(frame):
        keys = ["player_id", "league"]
        out = frame.groupby(keys)[stats].sum()
        out["matches"] = frame.groupby(keys)["match_id"].nunique()
        out["player"] = frame.groupby(keys)["player"].first()
        out["team"] = frame.groupby(keys)["team"].agg(lambda s: s.mode().iloc[0])
        return out.reset_index().round(2)

    Path("data").mkdir(exist_ok=True)
    season_totals(df).to_csv("data/season.csv", index=False)
    pd.concat([season_totals(df[df.half == h]).assign(half=h) for h in (1, 2)]).to_csv(
        "data/halves.csv", index=False)
    print(f"Processed {len(matches)} matches, {df.player_id.nunique()} players used at centre-back")


if __name__ == "__main__":
    main()
