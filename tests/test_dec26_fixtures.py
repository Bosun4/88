"""A fixture must resolve to the same teams before and after kickoff."""
from copy import deepcopy

import pytest

from scripts.espn_context import fixture_teams
from scripts.espn_results import match_result


@pytest.mark.parametrize('league,home,away,h,a,at,score', [
    ('澳超', '西悉尼', '纽喷气机', ('13696', 'Western Sydney Wanderers FC'), ('5323', 'Newcastle Jets'), '2026-12-26T08:40Z', '4-2'),
    ('英超', '伊普斯', '布伦特', ('373', 'Ipswich Town'), ('337', 'Brentford'), '2026-12-26T15:00Z', '0-0'),
    ('英冠', '谢菲联', '米堡', ('398', 'Sheffield United'), ('369', 'Middlesbrough'), '2026-12-26T12:30Z', '1-0'),
    ('英冠', '加的夫城', '米尔沃尔', ('347', 'Cardiff City'), ('391', 'Millwall'), '2026-12-26T15:00Z', '0-1'),
    ('葡超', '里斯本', '埃斯托里', ('2250', 'Sporting CP'), ('12216', 'Estoril'), '2026-12-22T20:45Z', '3-1'),
])
def test_round_aliases_require_unique_fixture_and_preserve_sides(league, home, away, h, a, at, score):
    row = dict(league=league, home_team=home, away_team=away, kickoff_at=at)
    game = dict(date=at, status={'type': {'name': 'STATUS_SCHEDULED', 'completed': False}},
                competitors=[{'homeAway': side, 'team': {'id': team[0], 'displayName': team[1]}}
                             for side, team in [('away', a), ('home', h)]])
    event = dict(id='123', competitions=[game])
    stamp = '2026-12-27T08:45:00Z'
    assert fixture_teams(row, [event]) == {'home': h[0], 'away': a[0]}
    assert not fixture_teams(row, [event, deepcopy(event)])
    assert not fixture_teams(dict(row, home_team=away, away_team=home), [event])
    assert not fixture_teams(dict(row, kickoff_at='2026-12-27T15:00Z'), [event])
    assert not fixture_teams(dict(row, league='英联赛杯'), [event])
    assert match_result(row, [event], stamp) is None
    game['status']['type'].update(name='STATUS_FULL_TIME', completed=True)
    for team, goals in zip(game['competitors'], reversed(score.split('-'))):
        team['score'] = goals
    assert not fixture_teams(row, [event])
    assert match_result(row, [event], stamp)['actual_score'] == score
    assert match_result(row, [event, deepcopy(event)], stamp) is None
