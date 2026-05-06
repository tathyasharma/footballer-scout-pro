"""
report_generator.py
Uses Claude API to generate automated scouting reports for players.
"""

import anthropic
import pandas as pd
import os

def generate_report(player_data: dict, api_key: str) -> str:
    """
    Generate a scouting report for a player using Claude API.
    
    player_data: dict with player stats
    api_key: Anthropic API key
    """
    client = anthropic.Anthropic(api_key=api_key)

    prompt = f"""You are a professional football scout. Generate a concise scouting report for the following center-back based on their defensive statistics.

Player: {player_data.get('Player', 'Unknown')}
Club: {player_data.get('Squad', 'Unknown')}
League: {player_data.get('Comp', 'Unknown')}
Age: {player_data.get('Age', 'Unknown')}
90s Played: {player_data.get('90s', 'Unknown')}
Tackles: {player_data.get('Tkl', 'N/A')}
Tackles Won: {player_data.get('TklW', 'N/A')}
Interceptions: {player_data.get('Int', 'N/A')}
Clearances: {player_data.get('Clr', 'N/A')}
Blocks: {player_data.get('Blocks', 'N/A')}
Errors: {player_data.get('Err', 'N/A')}
Defensive Score: {player_data.get('defensive_score', 'N/A')}/100

Write a 3-paragraph scouting report covering:
1. Overall defensive profile and strengths
2. Areas for improvement
3. Recruitment recommendation (sign / monitor / pass)

Keep it professional and concise."""

    message = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}]
    )

    return message.content[0].text


def generate_reports_for_top_players(data_path="data/players_clean.csv", 
                                      api_key=None, 
                                      top_n=10):
    """Generate reports for top N players by defensive score."""
    if not api_key:
        api_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not api_key:
        raise ValueError("No API key provided. Set ANTHROPIC_API_KEY env variable.")

    df = pd.read_csv(data_path)
    
    if "defensive_score" not in df.columns:
        raise ValueError("Run preprocess.py first to generate defensive_score.")

    top_players = df.nlargest(top_n, "defensive_score")
    
    reports = {}
    for _, player in top_players.iterrows():
        print(f"Generating report for {player['Player']}...")
        report = generate_report(player.to_dict(), api_key)
        reports[player["Player"]] = report
        
    os.makedirs("reports", exist_ok=True)
    
    # Save all reports to a text file
    with open("reports/scouting_reports.txt", "w") as f:
        for player_name, report in reports.items():
            f.write(f"{'='*60}\n")
            f.write(f"PLAYER: {player_name}\n")
            f.write(f"{'='*60}\n")
            f.write(report)
            f.write("\n\n")
    
    print(f"Reports saved to reports/scouting_reports.txt")
    return reports


if __name__ == "__main__":
    import sys
    api_key = sys.argv[1] if len(sys.argv) > 1 else None
    generate_reports_for_top_players(api_key=api_key)
