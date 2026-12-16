"""Publication invariants at the junction between GPT, matrix and evidence."""
import asyncio
import json
from copy import deepcopy

import pytest

from scripts import espn_context, espn_results, joint_refine, score_balance
from scripts.linked_markets import candidate_market_paths, score_comparison
from scripts.secondary_score import register_comparison
from test_numbered_ai_endpoints import _Resp, _Session, predict, provider_env
from test_score_balance import HIGH, fixture
from test_secondary_score import example, feedback, QUOTES


def draw_matrix(priced=True):
    prices = {(h, a): .8 / 63 for h in range(8) for a in range(8)}
    prices[1, 1] = .2
    return dict(available=True, P=prices, top_scores=[{'score': '1-1', 'prob': .2}],
                markets_used=['胜平负', '总进球', '正确比分'], direction_probs={}, total_goals_curve={},
                expected_goals=3, btts_prob=.5, handicap_line=-1, residuals={}, incoherence=.11,
                correct_score_mode='conditional', quoted_scores={'1-1': 6} if priced else {},
                **{'lambda': (1, 1)})


@pytest.mark.parametrize('count,scored,priced,allow', [
    (0, 0, True, False), (1, 1, True, False), (2, 0, True, False),
    (2, 2, False, False), (2, 2, True, True), (2, 3, True, False)])
def test_matrix_draw_requires_two_verified_paths_and_direct_price(monkeypatch, count, scored, priced, allow):
    monkeypatch.setattr(joint_refine, 'solve_matrix', lambda m: draw_matrix(priced))
    samples = {'home': dict(n=3, scored=2, conceded=1), 'away': dict(n=count, scored=scored, conceded=count)}
    p = {'predicted_score': '2-1', 'final_direction': 'home', 'recommend_gate_pass': True,
         'recommendation': {'tier': 'A', 'is_recommended': True}, 'risk_score_candidates': [{'score': '1-1'}],
         'score_comparison': {'one_one_evidence': samples}}
    joint_refine.apply_joint_refine(p, {})
    s = p['score_scenarios']
    assert p['predicted_score'] == s['primary'] == ('1-1' if allow else '2-1')
    assert p['final_direction'] == ('draw' if allow else 'home')
    assert p['score_refine_audit']['changed'] is allow
    assert ('matrix_veto' in s) is not allow
    assert p['recommendation']['tier'] == 'C' and not p['recommend_gate_pass']
    assert not p['recommendation']['is_recommended'] and p['recommendation']['bet_action'] == 'no_bet'
    assert all(v['score'] != s['primary'] for v in p['risk_score_candidates'])


def test_matching_draw_is_neither_a_rewrite_nor_a_veto(monkeypatch):
    monkeypatch.setattr(joint_refine, 'solve_matrix', lambda m: draw_matrix())
    p = joint_refine.apply_joint_refine({'predicted_score': '1-1', 'final_direction': 'draw'}, {})
    assert p['score_scenarios']['matrix_agrees'] and p['score_scenarios']['selection'] == 'gpt'
    assert p['score_refine_audit']['reason'] == 'matrix_agrees'
    assert not any(w.startswith('joint_score_sniped') for w in p['validation_warnings'])


def test_draw_veto_is_not_reversed_by_later_promotions(monkeypatch):
    p = example()
    p['score_scenarios']['matrix_veto'] = {'score': '1-1'}
    register_comparison(p, QUOTES, feedback())
    assert p['score_scenarios']['secondary_review']['selected_method'] is None
    assert p['predicted_score'] == '2-0'
    row = fixture()
    p['score_comparison'] = {'one_one_evidence': {s: dict(n=3, scored=1, conceded=2) for s in ('home','away')}}
    monkeypatch.setattr(score_balance, 'can_promote', lambda counts: True)
    score_balance.apply_balance(p, row['market_quotes'], row)
    audit = p['score_scenarios']['price_balance']
    assert audit['candidate']['score'] == '1-1' and not audit['promoted']
    assert p['predicted_score'] == '2-0'


def deep_market(line):
    row = fixture({**HIGH, '7+': 10})
    q = row['market_quotes']
    q.update(result={}, handicap={'home_cover': 1.8, 'draw': 4, 'away_cover': 3.2})
    row['prediction']['linked_markets'] = {'home_handicap': line}
    return row


@pytest.mark.parametrize('line,first,push', [(-3, '5-0', '4-1'), (3, '0-5', '1-4')])
def test_deep_line_is_reviewed_before_and_after_gpt_without_promoting(line, first, push):
    row = deep_market(line)
    p, q = row['prediction'], row['market_quotes']
    before = deepcopy(p['top3'])
    packet = score_comparison(q, line, {}, p['analysis_cutoff'])
    score_balance.apply_balance(p, q, row)
    contrast = p['score_scenarios']['handicap_comparison']
    assert contrast == packet['handicap_comparison'] and contrast['underdog_scored'] is None
    paths = {v['score']: v for v in candidate_market_paths(p, q, line)}
    assert paths[first]['roles'] == ['让球对照'] and paths[first]['result_odds'] is None
    assert paths[push]['handicap'] == 'draw' and paths[push]['handicap_odds'] == 4
    assert p['top3'] == before and not p['score_scenarios']['price_balance']['promoted']


@pytest.mark.parametrize('key', ['0', '1', '2', '3', '4', '5', '6', '7+'])
def test_partial_curve_never_invents_a_high_score(key):
    q = deep_market(-2)['market_quotes']
    del q['total_goals'][key]
    assert score_balance.handicap_comparison(q, -2, '3-0', {}) is None


def test_deep_comparison_excludes_late_odd_invalid_line_and_unquoted_scores():
    row = deep_market(-2)
    p, q = row['prediction'], row['market_quotes']
    row['captured_at'] = '2026-12-01T12:00:01Z'
    score_balance.apply_balance(p, q, row)
    assert 'handicap_comparison' not in p['score_scenarios']
    for line in (None, 1, -2.5, True):
        assert score_balance.handicap_comparison(q, line, '3-0', {}) is None
    q['correct_score'] = {'胜其他': 8, '5-0': 12, '4-1': 9}
    group = score_balance.handicap_comparison(q, -2, '4-1', {'away': {'n': 3, 'scored': 0}})
    assert group['underdog_scored'] == 0 and [v['score'] for v in group['paths']] == ['5-0']
    q['total_goals']['7+'] = 13
    assert score_balance.handicap_comparison(q, -2, '3-0', {}) is None


def test_generic_cup_requires_unique_kickoff_names_and_distinct_ids():
    row = dict(league='杯赛', home_team='巴黎圣曼', away_team='马姆洛迪', kickoff_at='2026-12-16T18:00:00Z')
    sides = [{'homeAway': k, 'team': {'id': str(i), 'displayName': espn_results.ALIASES[row[k+'_team']]}}
             for i, k in enumerate(('home', 'away'), 1)]
    game = dict(date=row['kickoff_at'], competitors=sides, status={'type': {'name': 'STATUS_SCHEDULED'}})
    event = dict(id='17', competitions=[game])
    assert espn_context.fixture_teams(row, [event]) == {'home': '1', 'away': '2'}
    for events in ([event, event], [dict(event, timeValid=False)], [dict(event, id=None)]):
        assert not espn_context.fixture_teams(row, events)
    assert not espn_context.fixture_teams(dict(row, kickoff_at=None), [event])
    assert not espn_context.fixture_teams(dict(row, away_team='其他队'), [event])
    sides[1]['team']['id'] = '1'
    assert not espn_context.fixture_teams(row, [event])
    game['status']['type'].update(name='STATUS_FULL_TIME', completed=True)
    for item in sides:
        item['score'] = '1'
    assert espn_results.match_result(row, [event], '2026-12-16T21:00:00Z') is None


@pytest.mark.parametrize('stream,reply', [(False, 'gpt-6.3-astra'), (True, 'gpt-6-astra'), (True, None),
                                           (False, '<html>untrusted</html>')])
def test_requested_and_reported_models_are_distinct(monkeypatch, provider_env, stream, reply):
    monkeypatch.delenv('GPT_MODEL')
    monkeypatch.setattr(_Resp, 'status', 200)
    async def text(self):
        choice = {'delta' if stream else 'message': {'content': '{"predictions":[{"match":1}]}'}, 'finish_reason': 'stop'}
        body = json.dumps({'model': reply, 'choices': [choice]})
        return 'data: ' + body + '\n\ndata: [DONE]\n' if stream else body
    monkeypatch.setattr(_Resp, 'text', text)
    session = _Session()
    _, obj, status = asyncio.run(predict.async_call_ai_json(session, 'gpt', 's', 'p', 'panel_final', [1]))
    assert status['ok'] and obj['predictions'][0]['match'] == 1
    assert len(session.calls) == 1 and session.calls[0][2]['model'] == status['model'] == 'gpt-6.3-astra'
    assert status.get('response_model') == (reply if reply and reply.startswith('gpt-') else None)


def test_inconsistent_stream_models_rejected():
    raw = '\n'.join('data: '+json.dumps({'model': name, 'choices': [{'finish_reason': 'stop'}]})
                    for name in ('gpt-6-astra', 'gpt-6.3-astra'))
    with pytest.raises(ValueError, match='inconsistent_stream_model'):
        predict._single_pass_sse_payload(raw)
