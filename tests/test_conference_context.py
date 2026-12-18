from copy import deepcopy
from datetime import datetime, timezone

import pytest

from scripts import espn_context as ctx, espn_results as results


def test_conference_fixture_identity_and_regular_time_are_separate():
    row = dict(league='欧协联', home_team='阿贾克斯', away_team='赫塔费', kickoff_at='2026-12-18T04:00:00+08:00')
    game = {'date': '2026-12-17T20:00:00Z', 'status': {'type': {'name': 'STATUS_SCHEDULED'}},
            'competitors': [{'homeAway': 'away', 'team': {'id': '2922', 'displayName': 'Getafe'}, 'score': '2'},
                            {'homeAway': 'home', 'team': {'id': '139', 'displayName': 'Ajax Amsterdam'}, 'score': '1'}]}
    event = {'id': '401915731', 'competitions': [game]}
    assert ctx.fixture_teams(row, [event]) == {'home':'139', 'away':'2922'}
    assert not ctx.fixture_teams(row, [event, deepcopy(event)])
    assert not ctx.fixture_teams(dict(row, home_team='赫塔费', away_team='阿贾克斯'), [event])
    assert not ctx.fixture_teams(dict(row, kickoff_at='2026-12-18T20:00:00Z'), [event])
    observed = '2026-12-18T01:00:00Z'
    assert not results.match_result(row, [event], observed)
    game['status']['type'].update(name='STATUS_FULL_TIME', completed=True)
    assert not ctx.fixture_teams(row, [event])
    assert results.match_result(row, [event], observed)['actual_score'] == '1-2'
    game['competitors'][0]['team']['id']='139'
    assert not results.match_result(row, [event], observed)


def test_empty_schedule_uses_dated_history_only_with_matching_identity(monkeypatch):
    calls = []
    returned_id = '139'

    class Response:
        def __init__(self, params):
            self.url = 'https://example.org/schedule' + ('?season=2026' if 'season' in params else '')
            self.events = [{'id': '11'}] if 'season' in params else []

        def raise_for_status(self):
            pass

        def json(self):
            return {'team': {'id': returned_id}, 'events': self.events}

    def get(url, params, timeout):
        calls.append(params)
        return Response(params)

    monkeypatch.setattr(ctx.requests, 'get', get)
    history, source = ctx.read_schedule('139', False)
    assert history == [{'id': '11'}] and '?season=' in source['source_url']
    assert calls == [{}, {'season': datetime.now(timezone.utc).year}]
    ctx.read_schedule('139', True)
    assert calls[2:] == [{'fixture':'true'}]
    returned_id = '2922'
    with pytest.raises(ValueError, match='unverified_schedule_identity'):
        ctx.read_schedule('139', False)
    assert calls[3:] == [{}]


def test_unmapped_competition_reports_gap_without_network():
    match = {'league': '未知联赛', 'kickoff_at': '2099-12-17T20:00:00Z'}
    ctx.fill_missing_context([match])
    assert match['collection_diagnostics'] == [{'source': 'espn', 'status': 'unsupported_league'}]
