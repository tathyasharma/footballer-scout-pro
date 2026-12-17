# Footballer Scout Pro ⚽

Centre-back scouting on the 2015/16 season of the Premier League, La Liga, Serie A and Ligue 1,
built from [StatsBomb open data](https://github.com/statsbomb/open-data) (1,517 matches).

## What it does
- **Builds the data:** counts each player's actions only while he was playing at centre-back,
  and adjusts defensive counts for how much of the ball his team had.
- **Ranks centre-backs:** a weighted percentile score (weights are in `scripts/scoring.py`).
- **Compares and searches:** radar charts and similar-player search.
- **Tests itself:** uses each player's first half-season to predict the second.
- **Drafts reports:** Claude API, given only the computed numbers.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
The processed data is included. To rebuild it (downloads every match):
```bash
python scripts/build_dataset.py
python scripts/evaluate.py
pytest
```
Reports need `ANTHROPIC_API_KEY`.

## Results
205 players had at least 450 centre-back minutes in both halves of the season.

| Predicting a top-30% second half | ROC AUC (5-fold, 10 repeats) |
|---|---|
| Reuse the first-half score | 0.742 ± 0.096 |
| Random Forest | 0.756 ± 0.087 |
| XGBoost | 0.755 ± 0.088 |

**The models do not meaningfully beat the simple baseline.** The difference is far smaller than the spread.

Passing numbers repeat well between halves (progressive passes 0.85, completion 0.72).
Tackle success (0.12) and errors (0.10) barely repeat, so they say little about a player from half a season.

## Limits
- One season, from 2015/16. This is a method demo, not current scouting advice.
- The score weights are a judgement call and have not been validated by a scout.
- Event data does not capture positioning, which matters a lot for centre-backs.
- "Progressive pass" here means a completed pass moving at least 10 yards towards goal.
