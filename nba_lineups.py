"""
Confirmed starting lineups for today's NBA games, from ESPN's public feed. Teams announce
their starters about 30 minutes before tip; until then ESPN lists no (or not exactly five)
starters for a team, and that team is skipped. The prop model uses them for minutes: the
2025-26 backtest found starting is worth about +4.8 minutes on its own
(research/backtest_2025_26/REPORT.md, section 3).

Only meaningful for today's games (it is a live feed, not history).

    python nba_lineups.py               # print every posted lineup for today
    python nba_lineups.py --team BOS
"""

import argparse
from datetime import date

import pandas as pd

from db import normalize_name, team_abbr

SCOREBOARD = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard'
ROSTER = ('https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{event}'
          '/competitions/{event}/competitors/{team}/roster')
COLS = ['team', 'player_name']
N_STARTERS = 5


def _get(url, params=None, timeout=10):
    import requests
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_lineups(game_date=None, get=_get):
    """[(team_abbr, event_id, espn_team_id)] for the day's games, then each team's starters.
    Returns a DataFrame COLS (team, player_name) holding only teams with exactly five starters."""
    day = (game_date or date.today().isoformat()).replace('-', '')
    rows = []
    for ev in get(SCOREBOARD, params={'dates': day}).get('events', []):
        for comp in ev.get('competitions', [])[:1]:
            for c in comp.get('competitors', []):
                abbr = team_abbr(c.get('team', {}).get('displayName', ''))
                if not abbr:
                    continue
                roster = get(ROSTER.format(event=ev['id'], team=c['id'])).get('entries', [])
                starters = [e for e in roster if e.get('starter')]
                if len(starters) != N_STARTERS:
                    continue
                for e in starters:
                    ref = (e.get('athlete') or {}).get('$ref')
                    if not ref:
                        continue
                    name = get(ref.replace('http://', 'https://')).get('fullName', '')
                    if name:
                        rows.append((abbr, name))
    return pd.DataFrame(rows, columns=COLS)


def starter_ids(lineups, team, players):
    """Player ids of `team`'s posted starters, matched by name against `players` (a DataFrame
    with player_id and player_name). Returns a set of five ids, or None unless all five match
    (a partial match would make the rest look like bench players)."""
    rep = lineups[lineups['team'] == team]
    if len(rep) != N_STARTERS:
        return None
    names = {normalize_name(n) for n in rep['player_name']}
    by_name = {normalize_name(r.player_name): int(r.player_id) for r in players.itertuples()}
    ids = {by_name[n] for n in names if n in by_name}
    return ids if len(ids) == N_STARTERS else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--team', help='team abbreviation, e.g. BOS')
    a = ap.parse_args()
    df = fetch_lineups()
    if a.team:
        df = df[df['team'] == a.team.upper()]
    if df.empty:
        print("No lineups posted yet.")
    for team, g in df.groupby('team'):
        print(f"{team}: {', '.join(g['player_name'])}")


if __name__ == '__main__':
    main()
