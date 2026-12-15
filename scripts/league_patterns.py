"""Rolling, same-source comparisons for the five major leagues, based on first locks."""
from datetime import timedelta

from .fixture_identity import fixture_key, kickoff_time
from .goal_anchors import classify
from .research_data import markets


LEAGUES = ('英超', '意甲', '西甲', '德甲', '法甲')
TRACKED = LEAGUES + ('荷甲', '法乙')


def favorite(result):
    if len(result) == 3:
        for side in ('home', 'away'):
            if all(result[side] < value for key, value in result.items() if key != side):
                return side
    return None


def league_rows(entries, history, observations, cutoff, since=None, before=None):
    """history is prior_quotes; observations are joined by verified lock hash."""
    index = {e['entry_sha256']: e['prediction_snapshot'] for e in entries if e.get('entry_sha256')}
    start = max(cutoff - timedelta(days=90), since) if since else cutoff - timedelta(days=90)
    rows = []
    for key, source, league, when, totals, digest in history:
        if not source or league not in TRACKED or not start <= when < min(before or cutoff, cutoff):
            continue
        finals = {s for at, s in observations.get(digest, ()) if at <= cutoff}
        if len(finals) != 1:
            continue
        h, a = map(int, finals.pop().split('-'))
        fav = favorite(markets(index[digest])['result'])
        loser = 'home' if h < a else 'away' if h > a else None
        rows.append((key, source, league, classify(totals)['combination'], {
            'n': 1, 'draw': h == a, 'nil_nil': h == a == 0, 'one_one': h == a == 1,
            'small': h+a <= 2, 'three_plus': h+a >= 3, 'four_plus': h+a >= 4, 'seven_plus': h+a >= 7,
            'four': h+a == 4, 'five_plus': h+a > 4, 'five_six': h+a in (5, 6),
            'favorites': fav is not None, 'lost': bool(fav and fav == loser), 'held': bool(fav and h == a),
        }))
    return rows


def compare_league(rows, source, league, *, exclude=None, combination=None):
    if league not in TRACKED or not source:
        return None
    def empty():
        return dict.fromkeys(('n', 'draw', 'nil_nil', 'one_one', 'small', 'three_plus', 'four_plus',
                              'four', 'five_plus', 'five_six', 'seven_plus', 'favorites', 'lost', 'held'), 0)
    local, peers = empty(), empty()
    same = empty() if combination is not None else None
    for key, provider, name, group, facts in rows:
        if key == exclude or source != provider or (name != league and name not in LEAGUES):
            continue
        target = local if name == league else peers
        for field, value in facts.items():
            target[field] += value
            if target is local and same is not None and combination == group:
                same[field] += value
    return {'league': league, 'source': source, 'window_days': 90, 'local': local, 'peers': peers,
            'peer_leagues': [name for name in LEAGUES if name != league],
            'combination': combination, 'same_combination': same}


def attach_league_review(match, rows, cutoff):
    kickoff = kickoff_time(match)
    if not kickoff or kickoff <= cutoff:
        return
    profile = compare_league(rows, match.get('source'), match.get('league'), exclude=fixture_key(match),
                             combination=classify(markets(match)['total_goals'])['combination'])
    if profile:
        match['league_quote_comparison']['league_review'] = profile
