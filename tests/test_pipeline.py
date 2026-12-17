import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_dataset import cb_minutes, elapsed, match_rows  # noqa: E402
from scripts.report_generator import MODEL, generate_report  # noqa: E402
from scripts.scoring import score, similar  # noqa: E402

LENGTHS = {1: 47.0, 2: 48.0}


def stint(position_id, start="00:00", end=None, from_period=1, to_period=None):
    return {"position_id": position_id, "from": start, "to": end,
            "from_period": from_period, "to_period": to_period}


def test_elapsed_includes_first_half_stoppage():
    assert elapsed(2, "45:00", LENGTHS) == 47.0


def test_only_centre_back_stints_count():
    player = {"positions": [stint(10, end="45:00", to_period=1), stint(4, "45:00", from_period=2)]}
    assert cb_minutes(player, LENGTHS) == 48.0  # second half only, including stoppage


def event(kind, team="A", player=1, position=4, **extra):
    return {"type": {"name": kind}, "team": {"name": team}, "player": {"id": player},
            "position": {"id": position}, "period": 1, "minute": 45, "second": 0,
            "location": [30, 40], **extra}


def test_match_rows_counts_and_adjusts_for_possession():
    lineups = [{"team_name": "A", "lineup": [
        {"player_id": 1, "player_name": "Stopper", "positions": [stint(4)]}]}]
    events = [
        event("Duel", duel={"type": {"name": "Tackle"}, "outcome": {"name": "Won"}}),
        event("Duel", duel={"type": {"name": "Tackle"}, "outcome": {"name": "Lost Out"}}),
        event("Pass", **{"pass": {"end_location": [50, 40], "aerial_won": True}}),
        event("Clearance", position=10, clearance={}),  # played elsewhere, so ignored
    ] + [event("Pass", team="B", player=9, **{"pass": {"end_location": [0, 0]}})] * 3
    row = match_rows(events, lineups)[0]
    assert (row["tackles"], row["tackles_won"], row["clearances"]) == (2, 1, 0)
    assert (row["passes_completed"], row["progressive_passes"], row["aerials_won"]) == (1, 1, 1)
    assert row["tackles_adj"] == 2 * 0.5 / 0.75  # opponents had 3 of the 4 passes


def test_score_ranking_and_similar():
    season = pd.read_csv(ROOT / "data" / "season.csv")
    scored = score(season, 900)
    assert (scored["minutes"] >= 900).all()
    assert scored["score"].between(0, 100).all()
    first = scored["player_id"].iloc[0]
    found = similar(scored, first, 3)
    assert len(found) == 3 and first not in set(found["player_id"])


def test_report_uses_only_computed_numbers():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")])

    player = score(pd.read_csv(ROOT / "data" / "season.csv"), 900).iloc[0]
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    assert generate_report(player, client=client) == "ok"
    assert sent["model"] == MODEL
    assert player["player"] in sent["messages"][0]["content"]
