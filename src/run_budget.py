"""Budgeted pull: 1 request of 50 posts per team per window (~50 reads = ~$0.25 each)."""
import sys, time
import x_api

TEAMS = ['Dallas Cowboys', 'New England Patriots', 'Seattle Seahawks', 'San Francisco 49ers',
         'Los Angeles Rams', 'Chicago Bears', 'Carolina Panthers', 'Tampa Bay Buccaneers',
         'Cincinnati Bengals', 'New Orleans Saints', 'Detroit Lions']
# (label, start, end-exclusive)
WINDOWS = [('preseason', '2026-08-29', '2026-09-10'),
           ('week1', '2026-09-09', '2026-09-15'),
           ('week2', '2026-09-17', '2026-09-22')]
x_api.READ_CAP = 1700   # $8.50 hard stop, leaves ~$0.55 of the $9.05

jobs = [(t, w) for w in WINDOWS for t in TEAMS if not (t == 'Dallas Cowboys' and w[0] == 'preseason')]
print(f"{len(jobs)} jobs, worst case {len(jobs) * 50} reads = ${len(jobs) * 50 * x_api.COST_PER_READ:.2f}")
for team, (label, start, end) in jobs:
    print(f"[{label}] {team}", flush=True)
    try:
        df = x_api.get_team_tweets(team, start, end, max_tweets=50, page_size=50, max_pages=1)
    except x_api.XApiError as e:
        print(f"STOPPING: {e}")
        break
    df['window'] = label
    df.to_csv(f"../data/{team.replace(' ', '_')}_{label}.csv", index=False)
    print(f"   kept {len(df)}  |  reads so far {x_api.READS} = ${x_api.READS * x_api.COST_PER_READ:.2f}", flush=True)
    time.sleep(1.1)
print(f"\nTOTAL reads {x_api.READS} = ${x_api.READS * x_api.COST_PER_READ:.2f}")
