"""Prematch regressions from the original 21 December v36 lock."""
from copy import deepcopy

import pytest

from scripts.espn_context import fixture_teams
from scripts.evidence_replay import read
from scripts.score_transition import _proposals

SNAPSHOT = 'data/snapshots/2026-12-21_today_morning_20261221_034258.json'


def test_sensitivity_checks_do_not_veto_structured_alternatives():
    restored = set()
    for row in read(SNAPSHOT)['matches']['today']:
        pred = row['prediction']
        previous = pred['score_scenarios']['transition_review']['excluded']
        picks, rejected = _proposals(pred, pred['top3'])
        restored.update((row['home_team'], s) for s in previous if s in picks)
        if row['home_team'] == '切尔西':
            assert {'1-3', '2-3'} <= rejected
    assert restored == {('麦克阿瑟','1-1'), ('麦克阿瑟','2-0'), ('麦克阿瑟','3-1'),
                        ('里奥阿维','0-4'), ('毕尔巴鄂','1-3'), ('毕尔巴鄂','2-1'),
                        ('法马利康','0-1'), ('法马利康','1-2')}


@pytest.mark.parametrize('veto', ['明确排除0-4', '明确剔除0-4后再看其他比分', '0-4不入选', '剔除0-4'])
def test_explicit_veto_survives_sampling_and_order_comments(veto):
    pred = dict(score_scenarios={}, predicted_score='0-3', analysis_policy='score-first-v36',
                reason='剔除历史 0–4 后仍失14球，不采纳0-4优先于1-3的排序。' + veto)
    ranked = [dict(score=s, logic='检查剔除异常主场后其余失球') for s in ('0-4', '1-3')]
    picks, rejected = _proposals(pred, ranked)
    assert set(picks) == {'1-3'} and '0-4' in rejected
    pred['score_scenarios']['matrix_veto'] = {'score': '1-3'}
    assert not _proposals(pred, ranked)[0]
    pred.update(analysis_policy='score-first-v34', score_scenarios={})
    assert not _proposals(pred, ranked)[0]


@pytest.mark.parametrize('index,home,away', [
    (0, ('19340', 'Macarthur FC'), ('5325', 'Central Coast Mariners FC')),
    (1, ('3822', 'Rio Ave'), ('1929', 'Benfica')),
    (4, ('12698', 'FC Famalicao'), ('437', 'FC Porto')),
])
def test_espn_names_are_competition_specific_and_still_require_unique_fixture(index, home, away):
    row = read(SNAPSHOT)['matches']['today'][index]
    competitors = [dict(homeAway=side, team=dict(id=key, displayName=name))
                   for side, (key, name) in zip(('home', 'away'), (home, away))]
    event = {'competitions': [dict(date=row['kickoff_at'], competitors=competitors,
                                    status={'type': {'name': 'STATUS_SCHEDULED', 'completed': False}})]}
    assert fixture_teams(row, [event]) == {'home': home[0], 'away': away[0]}
    assert not fixture_teams(row, [event, deepcopy(event)])
    assert not fixture_teams(dict(row, league='英超'), [event])
    assert not fixture_teams(dict(row, kickoff_at='2026-12-20T10:00:00Z'), [event])
    competitors[1]['team']['id'] = home[0]
    assert not fixture_teams(row, [event])
