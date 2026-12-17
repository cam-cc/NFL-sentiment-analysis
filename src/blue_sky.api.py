"""Collect posts about NFL teams from Bluesky (app.bsky.feed.searchPosts).

Needs BLUESKY_USERNAME / BLUESKY_PASSWORD in .env. Writes the same schema as x_api.py to
../data/<Team_Name>_<window>_bluesky.csv. Run from src/:  python blue_sky.api.py
"""
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from preprocess import clean_tweet, is_sales_tweet
from roberta import analyze_sentiment

load_dotenv()

SESSION_URL = "https://bsky.social/xrpc/com.atproto.server.createSession"
SEARCH_URL = "https://bsky.social/xrpc/app.bsky.feed.searchPosts"

TEAMS = ['Dallas Cowboys', 'New England Patriots', 'Seattle Seahawks', 'San Francisco 49ers',
         'Los Angeles Rams', 'Chicago Bears', 'Carolina Panthers', 'Tampa Bay Buccaneers',
         'Cincinnati Bengals', 'New Orleans Saints', 'Detroit Lions']
ALL_TEAMS = ['Arizona Cardinals', 'Atlanta Falcons', 'Baltimore Ravens', 'Buffalo Bills', 'Carolina Panthers',
             'Chicago Bears', 'Cincinnati Bengals', 'Cleveland Browns', 'Dallas Cowboys', 'Denver Broncos',
             'Detroit Lions', 'Green Bay Packers', 'Houston Texans', 'Indianapolis Colts', 'Jacksonville Jaguars',
             'Kansas City Chiefs', 'Las Vegas Raiders', 'Los Angeles Chargers', 'Los Angeles Rams', 'Miami Dolphins',
             'Minnesota Vikings', 'New England Patriots', 'New Orleans Saints', 'New York Giants', 'New York Jets',
             'Philadelphia Eagles', 'Pittsburgh Steelers', 'San Francisco 49ers', 'Seattle Seahawks',
             'Tampa Bay Buccaneers', 'Tennessee Titans', 'Washington Commanders']
MISSING_TEAMS = [t for t in ALL_TEAMS if t not in TEAMS]      # the 21 teams not covered by the first pull
# (label, start, end-exclusive) -- same windows as run_budget.py
WINDOWS = [('week3','2026-09-22','2026-09-29'),
            ('week4','2026-09-30','2026-10-06')
           ]



def bluesky_get_token():
    payload = {
        "identifier": os.getenv("BLUESKY_USERNAME"),
        "password": os.getenv("BLUESKY_PASSWORD"),
    }
    response = requests.post(SESSION_URL, json=payload, timeout=30)
    response.raise_for_status()
    session = response.json()
    return session["accessJwt"], session["refreshJwt"]


def _search(headers, params):
    for attempt in range(4):
        r = requests.get(SEARCH_URL, headers=headers, params=params, timeout=30)
        if r.status_code == 429:
            wait = max(int(r.headers.get("retry-after", 0)), 5 * (attempt + 1))
            print(f"  rate limited, sleeping {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited 4 times in a row")


def bluesky_get_tweets(team, start_date, end_date, max_tweets=25, access_token=None, max_pages=4):
    """start_date/end_date are YYYY-MM-DD; end_date is exclusive."""
    if access_token is None:
        access_token, _ = bluesky_get_token()
    headers = {"Authorization": f"Bearer {access_token}"}
    params = {
        "q": f'"{team}"',
        "limit": 100,
        "sort": "latest",
        "since": f"{start_date}T00:00:00Z",
        "until": f"{end_date}T00:00:00Z",
        "lang": "en",
    }
    seen, rows = set(), []
    for _ in range(max_pages):
        data = _search(headers, params)
        for post in data.get("posts", []):
            if len(rows) >= max_tweets:
                break
            text = clean_tweet(post.get("record", {}).get("text", ""))
            if not text or text in seen or is_sales_tweet(text):
                continue
            sentiment = analyze_sentiment(text)
            if sentiment is None:
                continue
            seen.add(text)
            rows.append({
                "username": post.get("author", {}).get("handle"),
                "timestamp": post.get("record", {}).get("createdAt"),
                "text": text,
                "team": team,
                "sentiment": sentiment["label"],
                "confidence": sentiment["score"],
                "roberta_raw_outputs": sentiment["raw_outputs"],
                "likes": post.get("likeCount"),
                "retweets": post.get("repostCount"),
            })
        cursor = data.get("cursor")
        if len(rows) >= max_tweets or not cursor:
            break
        params["cursor"] = cursor
        time.sleep(1)
    return pd.DataFrame(rows)


def main(teams=None):
    """python blue_sky.api.py            -> the original 11 teams
       python blue_sky.api.py --missing  -> the other 21 teams (skips any team/window csv that already exists)"""
    import sys
    missing_only = "--missing" in sys.argv
    teams = MISSING_TEAMS if missing_only else TEAMS
    token, _ = bluesky_get_token()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    for label, start, end in WINDOWS:
        for team in teams:
            path = os.path.join(out_dir, f"{team.replace(' ', '_')}_{label}_bluesky.csv")
            if missing_only and os.path.exists(path):
                continue
            print(f"[{label}] {team}", flush=True)
            df = bluesky_get_tweets(team, start, end, max_tweets=25, access_token=token)
            df['window'] = label
            df.to_csv(path, index=False)
            print(f"   kept {len(df)} -> {os.path.basename(path)}", flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
