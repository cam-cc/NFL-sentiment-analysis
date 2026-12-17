import sys
import x_api
from utils import *
from preprocess import *
import time
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

import os
import season

username = os.getenv('TWITTER_USERNAME')
password = os.getenv('TWITTER_PASSWORD')

if __name__ == "__main__":
    teams = [
        'Arizona Cardinals', 'Atlanta Falcons', 'Baltimore Ravens', 'Buffalo Bills',
        'Carolina Panthers', 'Chicago Bears', 'Cincinnati Bengals', 'Cleveland Browns',
        'Dallas Cowboys', 'Denver Broncos', 'Detroit Lions', 'Green Bay Packers',
        'Houston Texans', 'Indianapolis Colts', 'Jacksonville Jaguars', 'Kansas City Chiefs',
        'Las Vegas Raiders', 'Los Angeles Chargers', 'Los Angeles Rams', 'Miami Dolphins',
        'Minnesota Vikings', 'New England Patriots', 'New Orleans Saints', 'New York Giants',
        'New York Jets', 'Philadelphia Eagles', 'Pittsburgh Steelers', 'San Francisco 49ers',
        'Seattle Seahawks', 'Tampa Bay Buccaneers', 'Tennessee Titans', 'Washington Commanders'
    ]


    start_date = "2026-08-29"
    end_date = "2026-09-10"  # until: is exclusive, so this includes Sept 9

    #import from each game in the season directly 
    
    # Optional: pass team names as arguments to run just those (e.g. a one-team smoke test)
    if len(sys.argv) > 1:
        teams = [t for t in teams if t in sys.argv[1:]]

    for team in teams:
        print(f"Collecting tweets for {team}...")
        tweets_df = None
        try:
            tweets_df = x_api.get_team_tweets(
                team=team,
                start_date=start_date,
                end_date=end_date,
                max_tweets=100,
            )
        except x_api.XApiError as e:
            print(f"X API error for {team}: {e}")
            break
            
        except KeyboardInterrupt:
            print("\nCollection interrupted by user. Saving collected tweets...")
            if 'tweets_df' in locals() and tweets_df is not None:
                filename = f"{team.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}_partial.csv"
                tweets_df.to_csv(filename, index=False)
                print(f"Partial data saved to: {filename}")
        
        if tweets_df is not None and len(tweets_df) > 0:
            filename = f"../data/{team.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.csv"
            tweets_df.to_csv(filename, index=False)

            print(f"\nTotal tweets collected: {len(tweets_df)}")
            print("\nSentiment Distribution:")
            sentiment_counts = tweets_df['sentiment'].value_counts()
            for sentiment, count in sentiment_counts.items():
                percentage = (count / len(tweets_df)) * 100
                print(f"{sentiment}: {percentage:.1f}%")
            
            print(f"\nData saved to: {filename}")
        else:
            print("No tweets were collected. Please check your credentials and try again.")

