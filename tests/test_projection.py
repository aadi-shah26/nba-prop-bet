import numpy as np
import pandas as pd
import pytest

from feature_engineering import (PropParams, league_priors, opponent_factors, parse_stat,
                                 project_from_history, recency_weights, team_games_with_allowed)
from projection_model import PropContext


def test_parse_stat():
    assert parse_stat('pts') == 'PTS'
    assert parse_stat('3PM') == 'FG3M'
    assert parse_stat('p+r+a') == 'PRA'
    assert parse_stat('AR') == 'RA'
    with pytest.raises(ValueError):
        parse_stat('dunks')


def test_recency_weights():
    w = recency_weights(np.array([2025] * 3), 2025, half_life=1, prev_season_weight=0.5)
    assert w.tolist() == [0.25, 0.5, 1.0]
    w = recency_weights(np.array([2024, 2025]), 2025, half_life=1e9, prev_season_weight=0.5)
    assert w == pytest.approx([0.5, 1.0])


def _hist(n, pts, minutes=30.0, season=2025):
    return pd.DataFrame({'season': season, 'minutes': minutes, 'pts': pts, 'reb': 5, 'ast': 4,
                         'stl': 1, 'blk': 0, 'tov': 2, 'fg3m': 2}, index=range(n))


PRIORS = {'rate': {'pts': 0.5, 'reb': 0.2, 'ast': 0.12, 'stl': 0.03, 'blk': 0.02, 'tov': 0.05,
                   'fg3m': 0.04}, 'alpha': {k: 0.02 for k in
                                            ['PTS', 'REB', 'AST', 'STL', 'BLK', 'TOV', 'FG3M',
                                             'PRA', 'PR', 'PA', 'RA', 'SB']}}


def test_projection_scales_with_minutes_and_opponent():
    rng = np.random.default_rng(1)
    h = _hist(40, rng.poisson(24, 40))
    params = PropParams(rate_prior_minutes=0)
    base = project_from_history(h, 'PTS', 2025, PRIORS, params)
    assert base['mean'] == pytest.approx(h['pts'].mean(), rel=0.08)
    half = project_from_history(h, 'PTS', 2025, PRIORS, params, minutes=15)
    assert half['mean'] == pytest.approx(base['mean'] / 2)
    soft = project_from_history(h, 'PTS', 2025, PRIORS, params, opp_factor={'pts': 1.1})
    assert soft['mean'] == pytest.approx(base['mean'] * 1.1)
    assert base['var'] >= base['mean']   # never under-dispersed
    combo = project_from_history(h, 'PRA', 2025, PRIORS, params)
    assert combo['mean'] == pytest.approx(base['mean'] + 5 + 4, rel=1e-6)


def test_recent_games_matter_more():
    h = _hist(40, [10] * 30 + [30] * 10)
    p = project_from_history(h, 'PTS', 2025, PRIORS, PropParams(rate_prior_minutes=0))
    assert p['mean'] > (10 * 30 + 30 * 10) / 40   # above the flat average


def test_too_few_games():
    assert project_from_history(_hist(3, [20] * 3), 'PTS', 2025, PRIORS, PropParams()) is None


def test_opponent_factor_direction(league_conn):
    tg = pd.read_sql_query('SELECT * FROM team_games', league_conn)
    tga = team_games_with_allowed(tg)
    # make BOS concede 20 more points in every game
    tga.loc[tga['team'] == 'BOS', 'allowed_pts'] += 20
    f = opponent_factors(tga, '2099-01-01', 2025, PropParams())
    assert f['BOS']['pts'] > 1.05
    assert all(f[t]['pts'] < 1.0 for t in f if t != 'BOS')


def test_context_has_no_lookahead(league_conn):
    dates = [r[0] for r in league_conn.execute(
        "SELECT DISTINCT game_date FROM player_games WHERE season = 2025 ORDER BY game_date")]
    d = dates[30]
    ctx = PropContext(league_conn, d)
    assert ctx.player_games['game_date'].max() < d
    assert (ctx.tga['game_date'] < d).all() or ctx.tga['game_date'].max() < d
    pid = int(ctx.player_games['player_id'].iloc[0])
    p = ctx.project(pid, 'PTS', opponent='LAL')
    assert p is not None and p['last_game'] < d
    # adding a monster game ON the game date must not change the projection
    league_conn.execute("UPDATE player_games SET pts = 99 WHERE game_date = ?", (d,))
    p2 = PropContext(league_conn, d).project(pid, 'PTS', opponent='LAL')
    assert p2['mean'] == pytest.approx(p['mean'])


def test_league_priors(league_conn):
    pg = pd.read_sql_query('SELECT * FROM player_games', league_conn)
    pr = league_priors(pg)
    assert pr['rate']['pts'] == pytest.approx(pg['pts'].sum() / pg['minutes'].sum())
    assert all(a >= 0 for a in pr['alpha'].values())


def test_injury_minutes_adjustment(league_conn):
    from feature_engineering import VACATED_MIN_COEF
    dates = [r[0] for r in league_conn.execute(
        "SELECT DISTINCT game_date FROM player_games WHERE season = 2025 ORDER BY game_date")]
    ctx = PropContext(league_conn, dates[30])
    team = ctx.player_games['team'].iloc[0]
    pids = [int(p) for p in ctx.player_games[ctx.player_games['team'] == team]['player_id'].unique()]
    pid, tid = pids[0], pids[1]
    base = ctx.project(pid, 'PTS')
    out = ctx.project(pid, 'PTS', teammates_out=[tid])
    tm = ctx.minutes_projection(tid)
    expect = base['minutes_proj'] + VACATED_MIN_COEF * tm * base['minutes_proj'] / 240.0
    assert out['minutes_proj'] == pytest.approx(expect)
    assert out['injury_minutes']['vacated'] == pytest.approx(tm)
    assert out['mean'] > base['mean']
    # an explicit minutes override wins over the injury adjustment
    over = ctx.project(pid, 'PTS', minutes=20, teammates_out=[tid])
    assert over['minutes_proj'] == 20 and 'injury_minutes' not in over


def test_var_scale_per_stat():
    rng = np.random.default_rng(2)
    h = _hist(40, rng.poisson(24, 40))
    lo = project_from_history(h, 'PTS', 2025, PRIORS, PropParams(var_scale={'PTS': 0.5}))
    hi = project_from_history(h, 'PTS', 2025, PRIORS, PropParams(var_scale={'PTS': 2.0}))
    flat = project_from_history(h, 'PTS', 2025, PRIORS, PropParams(var_scale=2.0))
    assert lo['mean'] == pytest.approx(hi['mean'])
    assert hi['alpha'] == pytest.approx(4 * lo['alpha'])
    assert flat['alpha'] == pytest.approx(hi['alpha'])


def test_confirmed_starters_minutes(league_conn):
    from feature_engineering import START_MIN_COEF
    from nba_lineups import starter_ids
    import pandas as pd
    dates = [r[0] for r in league_conn.execute(
        "SELECT DISTINCT game_date FROM player_games WHERE season = 2025 ORDER BY game_date")]
    ctx = PropContext(league_conn, dates[30])
    team = ctx.player_games['team'].iloc[0]
    # the fixture's teams are tiny: treat seven league players as one roster
    pool = ctx.player_games.drop_duplicates('player_id')[['player_id', 'player_name']]
    pool = pool[[ctx.minutes_projection(p) is not None for p in pool['player_id']]].head(7)
    assert len(pool) == 7
    ctx.team_players = lambda team, days=30: pool
    expected = ctx.expected_starters(team)
    assert len(expected) == 5
    others = [int(p) for p in pool['player_id'] if int(p) not in expected]
    usual, bench = sorted(expected)[0], others[0]
    # lineup posted exactly as expected: no change
    same = ctx.project(usual, 'PTS', starters=expected)
    assert 'lineup_minutes' not in same
    assert same['minutes_proj'] == pytest.approx(ctx.project(usual, 'PTS')['minutes_proj'])
    # a surprise starter gains the coefficient; a usual starter left out loses it
    swapped = (set(expected) - {usual}) | {bench}
    up = ctx.project(bench, 'PTS', starters=swapped)
    assert up['lineup_minutes']['starting']
    assert up['minutes_proj'] == pytest.approx(ctx.minutes_projection(bench) + START_MIN_COEF)
    down = ctx.project(usual, 'PTS', starters=swapped)
    assert not down['lineup_minutes']['starting']
    assert down['minutes_proj'] == pytest.approx(ctx.minutes_projection(usual) - START_MIN_COEF)
    # a manual minutes override wins; an incomplete lineup is ignored
    assert 'lineup_minutes' not in ctx.project(bench, 'PTS', minutes=20, starters=swapped)
    assert 'lineup_minutes' not in ctx.project(bench, 'PTS', starters=set(list(swapped)[:4]))
    # starters combine with injuries
    both = ctx.project(bench, 'PTS', starters=swapped, teammates_out=[others[1]])
    assert both['lineup_minutes']['starting']
    assert both['minutes_proj'] > up['minutes_proj']
    assert both['injury_minutes']['added'] == pytest.approx(both['minutes_proj'] - up['minutes_proj'])
    # an Out teammate no longer counts as an expected starter: the next man up is not a surprise
    assert 'lineup_minutes' not in ctx.project(bench, 'PTS', starters=swapped, teammates_out=[usual])


def test_starter_ids_needs_all_five():
    import pandas as pd
    from nba_lineups import starter_ids
    lineups = pd.DataFrame({'team': ['BOS'] * 5, 'player_name': ['Jayson Tatum', 'Derrick White',
                            'Paul George', 'Neemias Queta', 'Jordan Walsh']})
    players = pd.DataFrame({'player_id': [1, 2, 3, 4, 5, 6],
                            'player_name': ['Jayson Tatum', 'Derrick White', 'Paul George',
                                            'Neemias Queta', 'Jordan Walsh', 'Sam Hauser']})
    assert starter_ids(lineups, 'BOS', players) == {1, 2, 3, 4, 5}
    assert starter_ids(lineups, 'BOS', players.iloc[[0, 1, 2, 3, 5]]) is None   # one unmatched
    assert starter_ids(lineups, 'ATL', players) is None


def test_fetch_lineups_skips_unposted_teams(monkeypatch):
    import nba_lineups
    monkeypatch.setattr(nba_lineups, 'team_abbr', lambda n: {'Boston Celtics': 'BOS', 'Atlanta Hawks': 'ATL'}[n])
    def get(url, params=None):
        if 'scoreboard' in url:
            return {'events': [{'id': '9', 'competitions': [{'competitors': [
                {'id': '2', 'team': {'displayName': 'Boston Celtics'}},
                {'id': '1', 'team': {'displayName': 'Atlanta Hawks'}}]}]}]}
        if url.endswith('/competitors/2/roster'):
            return {'entries': [{'starter': True, 'athlete': {'$ref': f'http://x/{i}'}} for i in range(5)]}
        if url.endswith('/competitors/1/roster'):
            return {'entries': [{'starter': i < 3, 'athlete': {'$ref': f'http://x/{i}'}} for i in range(12)]}
        return {'fullName': 'P' + url[-1]}
    df = nba_lineups.fetch_lineups('2026-12-08', get=get)
    assert set(df['team']) == {'BOS'} and len(df) == 5
