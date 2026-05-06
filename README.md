# Footballer Scout Pro ⚽

AI-powered center-back recruitment system inspired by Liverpool FC's data analytics approach.

## Stack
- Python, Pandas, NumPy
- BeautifulSoup (web scraping)
- Scikit-learn (Random Forest)
- XGBoost
- Anthropic Claude API (scouting reports)
- Streamlit + Plotly (dashboard)

## How it works
1. Scrape defensive stats from FBref
2. Clean and engineer features
3. Train Random Forest + XGBoost to identify elite players
4. Generate AI scouting reports via Claude API
5. Visualize everything in Streamlit dashboard

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
# Step 1: Scrape data
python scripts/scraper.py

# Step 2: Preprocess
python scripts/preprocess.py

# Step 3: Train models
python scripts/train_models.py

# Step 4: Generate reports (needs API key)
python scripts/report_generator.py YOUR_ANTHROPIC_API_KEY

# Step 5: Launch dashboard
streamlit run app.py
```
