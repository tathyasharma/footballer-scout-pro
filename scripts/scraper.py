"""
scraper.py
Scrapes center-back statistics from FBref using BeautifulSoup and Pandas.
Saves raw data to data/players_raw.csv
"""

import requests
import pandas as pd
from bs4 import BeautifulSoup
import time

FBREF_URL = "https://fbref.com/en/comps/Big5/defense/players/Big-5-European-Leagues-Stats"