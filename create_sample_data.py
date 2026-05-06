import pandas as pd
import numpy as np

np.random.seed(42)
n = 100

players = [f"Player_{i}" for i in range(1, n+1)]
squads = ["Liverpool", "Arsenal", "Man City", "Chelsea", "Barcelona", "Real Madrid", "Bayern", "PSG"] * 13
comps = ["Premier League", "La Liga", "Bundesliga", "Ligue 1"] * 25
ages = np.random.randint(18, 35, n)
nineties = np.random.uniform(5, 35, n).round(1)
tkl = np.random.uniform(1, 6, n).round(1)
tklw = (tkl * np.random.uniform(0.5, 0.9, n)).round(1)
blocks = np.random.uniform(0.5, 3, n).round(1)
ints = np.random.uniform(0.5, 4, n).round(1)
clr = np.random.uniform(2, 10, n).round(1)
err = np.random.uniform(0, 0.5, n).round(2)

defensive_score = (tkl*0.3 + ints*0.25 + clr*0.25 + blocks*0.2)
defensive_score = ((defensive_score - defensive_score.min()) / (defensive_score.max() - defensive_score.min()) * 100).round(1)
is_elite = (defensive_score >= np.percentile(defensive_score, 70)).astype(int)

df = pd.DataFrame({
    "Player": players, "Squad": squads[:n], "Comp": comps[:n],
    "Age": ages, "90s": nineties, "Tkl": tkl, "TklW": tklw,
    "Blocks": blocks, "Int": ints, "Clr": clr, "Err": err,
    "defensive_score": defensive_score, "is_elite": is_elite
})

import os
os.makedirs("data", exist_ok=True)
df.to_csv("data/players_clean.csv", index=False)
print("Sample data created!")
