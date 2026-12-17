"""Merge every raw pull in data/ into one deduped file per platform: data_clean/tweets_dedup.csv (X) and data_clean/bluesky_dedup.csv.

Raw files are left untouched. Duplicates are matched on normalized text (case and
whitespace-insensitive) across all teams/windows; the earliest copy is kept.
Each row is tagged with the window it came from (preseason / week1 / week2).
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, CLEAN = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_clean")


def window_of(path: str) -> str:
    name = os.path.basename(path)
    for w in ("preseason", "week1", "week2"):
        if f"_{w}" in name:
            return w
    return "preseason"   # Dallas's first pull (Dallas_Cowboys_<date>.csv) covered the preseason window


def dedupe(platform: str) -> None:
    """platform: 'tweets' (X files) or 'bluesky' (files ending _bluesky.csv). Output: data_clean/<platform>_dedup.csv"""
    frames = []
    for path in sorted(glob.glob(os.path.join(RAW, "*.csv"))):
        if path.endswith("_bluesky.csv") != (platform == "bluesky"):
            continue
        df = pd.read_csv(path)
        df["window"] = window_of(path)
        df["source_file"] = os.path.basename(path)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    df["_key"] = df["text"].str.lower().str.split().str.join(" ")
    df = df.sort_values("timestamp").drop_duplicates("_key", keep="first").drop(columns="_key")
    os.makedirs(CLEAN, exist_ok=True)
    out = os.path.join(CLEAN, f"{platform}_dedup.csv")
    df.sort_values(["team", "timestamp"]).to_csv(out, index=False)
    print(f"{before} tweets -> {len(df)} after dedupe ({before - len(df)} removed) -> {out}")
    print(df.groupby("window").size().to_dict())


def main():
    for platform in ("tweets", "bluesky"):
        dedupe(platform)


if __name__ == "__main__":
    main()
