"""Collect tweets about a team through the official X API (full-archive search).

Needs X_BEARER_TOKEN in .env. Replaces the Selenium scraper in twitter_scrape.py.
Pay-per-use pricing means every post read costs money, so this fetches the minimum:
one page of `page_size` posts per team, and only pages further if the sales/duplicate
filters leave it short of `max_tweets` (capped by `max_pages`).
"""
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from preprocess import clean_tweet, is_sales_tweet
from roberta import analyze_sentiment

load_dotenv()

SEARCH_ALL = "https://api.x.com/2/tweets/search/all"
COST_PER_READ = 0.005   # USD, measured: $0.95 for 190 reads
READS = 0               # post reads this process has paid for
READ_CAP = None         # abort before a request if it could push READS past this




class XApiError(RuntimeError):
    pass


def _headers():
    token = os.getenv("X_BEARER_TOKEN")
    if not token:
        raise XApiError("X_BEARER_TOKEN is not set in .env")
    return {"Authorization": f"Bearer {token}"}


def build_query(team: str) -> str:
    # Same filters the Selenium scraper used: English, no retweets/replies/media.
    return f'"{team}" lang:en -is:retweet -is:reply -has:media'


def fetch_page(query, start_time, end_time, page_size=100, next_token=None):
    params = {
        "query": query,
        "start_time": start_time,
        "end_time": end_time,          # exclusive
        "max_results": page_size,      # full-archive allows 10-500
        "tweet.fields": "created_at,public_metrics,lang,author_id",
        "sort_order": "recency",
    }
    if next_token:
        params["next_token"] = next_token
    global READS
    if READ_CAP is not None and READS + page_size > READ_CAP:
        raise XApiError(f"Spend cap reached: {READS} reads (${READS * COST_PER_READ:.2f}) of {READ_CAP}")
    for attempt in range(3):
        r = requests.get(SEARCH_ALL, headers=_headers(), params=params, timeout=30)
        if r.status_code == 429:
            wait = max(int(r.headers.get("retry-after", 0)), 5 * (attempt + 1))
            print(f"Rate limited, sleeping {wait}s...")
            time.sleep(wait)
            continue
        if r.status_code != 200:
            raise XApiError(f"X API {r.status_code}: {r.text[:500]}")
        out = r.json()
        READS += len(out.get("data", []))
        return out
    raise XApiError("Rate limited three times in a row")


def get_team_tweets(team, start_date, end_date, max_tweets=100, page_size=100, max_pages=3):
    """start_date/end_date are YYYY-MM-DD; end_date is exclusive."""
    query = build_query(team)
    start_time, end_time = f"{start_date}T00:00:00Z", f"{end_date}T00:00:00Z"
    seen, rows, next_token = set(), [], None

    for page in range(max_pages):
        data = fetch_page(query, start_time, end_time, page_size, next_token)
        posts = data.get("data", [])
        print(f"  page {page + 1}: {len(posts)} posts returned")
        for post in posts:
            if len(rows) >= max_tweets:
                break
            text = clean_tweet(post["text"])
            if not text or text in seen or is_sales_tweet(text):
                continue
            sentiment = analyze_sentiment(text)
            if sentiment is None:
                continue
            seen.add(text)
            rows.append({
                "username": post.get("author_id"),   # API returns the id; expansions would cost extra reads
                "timestamp": post.get("created_at"),
                "text": text,
                "team": team,
                "sentiment": sentiment["label"],
                "confidence": sentiment["score"],
                "roberta_raw_outputs": sentiment["raw_outputs"],
                "likes": post.get("public_metrics", {}).get("like_count"),
                "retweets": post.get("public_metrics", {}).get("retweet_count"),
            })
        next_token = data.get("meta", {}).get("next_token")
        if len(rows) >= max_tweets or not next_token:
            break
        time.sleep(1.1)  # full-archive limit is 1 request/second

    return pd.DataFrame(rows)
