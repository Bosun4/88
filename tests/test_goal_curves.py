from datetime import timedelta
from pathlib import Path
import json

import pytest

from scripts.adaptive_lines import BANDS, apply_lines, prior_sample
from scripts.curve_report import band, evaluate, report
from scripts.fixture_identity import parse_time
from scripts.goal_peaks import LABELS, curve, peak_model, signals


ROOT = Path(__file__).resolve().parents[1]


def prices(four=4.10, five=6.50):
    return dict(zip(LABELS, [12, 5, 3.7, 3.4, four, five, 11, 21]))


def market(reverse=False):
    rows = []
    for day in range(10):
        for p, q, result in [(4.10, 7, 4), (4.15, 8, 4), (4.05, 5.75, 5),
                             (4.00, 5.75, 5), (4.00, 7, 3), (3.90, 7, 1)]:
            rows.append((day, prices(p, q), 1 if reverse and day >= 7 else result))
    return peak_model(rows, BANDS)


def test_two_price_crossing_has_open_lower_bound_and_needs_later_support():
    fit = market()
    assert fit['peaks']['4']['status'] == 'supported'
    assert '4' in signals(fit, prices(4.15))['peak_hits']
    hit = signals(fit, prices(4.05, 5.75))
    assert '4' not in hit['peak_hits']
    assert hit['crossings'] == [{'from': '4', 'to': '5'}]
    assert not signals(fit, prices(4.05, 5.76))['crossings']
    assert not signals(fit, prices(4.06, 5.75))['crossings']
    failed = market(True)
    assert failed['peaks']['4']['cut'] == fit['peaks']['4']['cut']
    assert failed['links']['4']['candidate']['cut'] == fit['links']['4']['candidate']['cut']
    assert not signals(failed, prices(4.05, 5.75))['crossings']


def test_curve_and_scores_respect_endpoints_and_open_tail():
    assert band('0-0') == 0 and band('6-0') == 6 and band('8-3') == 7
    c = curve(prices())
    assert c['mode'] == 3 and sum(c['mass']) == pytest.approx(1)
    assert len(c['slope']) == 7 and len(c['curvature']) == 6
    assert curve({k: p*2 for k,p in prices().items()}) == c
    for v in (None, True, 0, float('nan'), 4.051):
        assert not curve(prices(v)) and not signals(market(), prices(v))
    assert evaluate([0]*7+[1], 7) == [0.,0.,0.]
    assert evaluate([0]*7+[1], 0)[1:] == [2.,1.]


def test_replay_does_not_use_future_observations_or_duplicate_locks():
    end = parse_time('2026-12-18T22:00:00Z')
    match = ('A', 'wencai', '甲', end-timedelta(days=1), prices(), 'a')
    row = {'source':'wencai', 'league':'甲'}
    assert not prior_sample(row, [match], {'a':[(end,'1-1')]}, end)[1]
    obs = {'a':[(end-timedelta(hours=1),'4-1'),(end+timedelta(days=1),'0-1')]}
    assert prior_sample(row, [match,match], obs, end)[1] == [(match[3].date(), prices(), 5)]
    assert not prior_sample(row, [match], obs, end+timedelta(days=2))[1]


def test_supported_step_can_promote_only_with_score_and_team_checks():
    from copy import deepcopy
    sample = {'n':4,'blank':1,'scored':3,'clean':1,'scores_for_against':{'3-2':2}}
    info = {'venue_30':sample,'short_turnaround':False}
    context = {'teams':{'home':info,'away':info},'source':'wencai','table':{},'gaps':[]}
    lines = {'goal_ladder':signals(market(),prices(4.05,5.75)), 'paths':{}, 'context':context,
             'ranges':{'6+':.1},'bands':{k:{'level':'outside','recent_support':[]} for k in BANDS}}
    matrix = [[0.]*8 for _ in range(8)]
    matrix[3][2],matrix[2][2] = .11,.10
    pred = {'predicted_score':'2-2', 'top3':[{'score':s} for s in ('2-2','1-1','2-1')],
            'recommendation':{},'recommendation_tier':'A','recommend_gate_pass':True,
            'score_scenarios':{},'joint_matrix_audit':{'matrix':matrix},'adaptive_lines':lines,
            'market_quotes':{'correct_score':{'3-2':16, '胜其他':10}}}
    blocked = deepcopy(pred)
    blocked['adaptive_lines']['context']['gaps'] = ['home_absence_review']
    apply_lines(blocked)
    assert blocked['predicted_score'] == '2-2'
    apply_lines(pred)
    assert pred['predicted_score'] == '3-2' and pred['final_direction'] == 'home'
    assert not pred['recommend_gate_pass'] and pred['recommendation_tier'] == 'C'
    assert pred['adaptive_lines']['decision']['before'][0] == '2-2'


def test_each_replayed_lock_has_one_curve_or_a_reason_and_no_imputed_results():
    data = report(ROOT)
    rows = data['matches']
    assert len({r['id'] for r in rows+data['excluded']}) == data['summary']['locks']
    for r in rows:
        assert parse_time(r['cutoff']) <= parse_time(r['locked']) < parse_time(r['kickoff_at'])
        assert len(r['prices']) == len(r['curve']['mass']) == 8
        assert sum(r['curve']['mass']) == pytest.approx(1)
        if r['score'] is None:
            assert r['actual'] is None and 'loss' not in r
        else:
            assert r['actual'] == band(r['score'])
            assert parse_time(r['observed']) > parse_time(r['kickoff_at'])
    assert sum(data['summary']['actual']) == sum(r['score'] is not None for r in rows)
    cases = json.loads((ROOT/'reports/market-comparison-2026-12-19-curves.json').read_bytes())
    for r in cases:
        if 'first_two_periods' in r:
            assert r['actual_score'] == '-'.join(str(sum(t)) for t in r['first_two_periods'])
