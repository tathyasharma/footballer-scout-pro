"""Draft a short scouting report with the Claude API, using only the computed numbers.

Usage: python scripts/report_generator.py "Virgil van Dijk"   (needs ANTHROPIC_API_KEY)
"""
import sys
from pathlib import Path

import anthropic
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.scoring import METRICS, score  # noqa: E402

MODEL = "claude-haiku-5-5"


def build_prompt(player):
    lines = [f"- {m}: {player[m]:.1f} (percentile {player[f'{m}_pctl']:.0f})"
             for m in METRICS if pd.notna(player[m])]
    return (
        "You are a football scout writing about a centre-back, based on 2015/16 season data.\n"
        "Use only the numbers below. Do not add facts about the player, his age, fitness, "
        "transfers or later career. p90 means per 90 minutes; defensive counts are possession-adjusted.\n"
        "For errors and fouls, a high percentile is bad. Clearances reflect style more than quality.\n\n"
        f"Player: {player['player']} ({player['team']}, {player['league']})\n"
        f"Minutes at centre-back: {player['minutes']:.0f}\n"
        f"Overall score: {player['score']}/100\n" + "\n".join(lines) +
        "\n\nWrite three short paragraphs: strengths, weaknesses, and whether to shortlist him."
    )


def generate_report(player, api_key=None, client=None):
    client = client or anthropic.Anthropic(api_key=api_key)  # falls back to ANTHROPIC_API_KEY
    message = client.messages.create(
        model=MODEL, max_tokens=1500,
        messages=[{"role": "user", "content": build_prompt(player)}])
    return "".join(block.text for block in message.content if block.type == "text")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: python scripts/report_generator.py "Player Name"')
    scored = score(pd.read_csv("data/season.csv"), 900)
    found = scored[scored["player"].str.lower() == sys.argv[1].lower()]
    if found.empty:
        sys.exit("No centre-back with that name and at least 900 minutes.")
    print(generate_report(found.iloc[0]))
