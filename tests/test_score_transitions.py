from copy import deepcopy
from pathlib import Path
import json
import pytest

from scripts.score_transition import apply_transitions
from scripts.transition_report import prepare, metrics
from scripts.international import confirmed
from scripts.fixture_identity import parse_time


@pytest.fixture(scope='module')
def rows():
    file = Path('data/snapshots/2026-12-17_today_evening_20261217_181714.json')
    return {r['home_team']: r for r in json.loads(file.read_bytes())['matches']['today']}


def fixture(rows, name='亚特兰大'):
    raw = rows[name]
    return prepare(raw, raw['analysis_cutoff'])


def run(p):
    apply_transitions(p)
    return p['score_scenarios']['transition_review']


def test_full_publish_path_keeps_original_and_exposes_group_price(rows):
    import sys
    sys.path.insert(0, 'scripts')
    try:
        import predict
        for team, main, new in [('亚特兰大','3-0','4-0'), ('摩纳哥','4-0','6-0')]:
            raw = deepcopy(rows[team])
            answer = raw.pop('prediction')['role_reports']['final']['report']
            answer['analysis_policy'] = 'score-first-v31'
            saved = deepcopy(answer)
            p = predict.adapt_ai_to_frontend(answer, predict.normalize_match(raw))
            assert answer == saved and p['gpt_score'] == p['final_referee_score'] == main
            assert p['predicted_score'] == p['top3'][0]['score'] == new
            assert p['top_score_candidates'][0] == (new, None)
            assert p['final_direction'] == 'home' and p['expected_total_goals'] == int(new[0])
            assert not p['recommend_gate_pass'] and p['recommendation']['bet_action'] == 'no_bet'
            assert new not in {x['score'] for x in p['risk_score_candidates']}
            assert 'price_balance' not in p['score_scenarios']
            path = p['candidate_market_paths'][0]
            assert path['score'] == new and path['handicap'] == 'home_cover'
            if new == '6-0':
                assert path['score_odds'] is None and path['selection_odds'] == 3.25
                assert path['score_selection'] == '胜其他' and path['total'] == '6'
            frozen = deepcopy(p)
            apply_transitions(p)
            assert p == frozen
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize('problem', ['cutoff','veto','reject','missing','unsupported','short','conflict','point','thin','no_reason','twice'])
def test_four_requires_independent_checks(rows, problem):
    p = fixture(rows)
    if problem == 'cutoff': p['analysis_cutoff'] = '2020-01-01T00:00:00Z'
    if problem == 'veto': p['score_scenarios']['matrix_veto'] = {'score':'4-0'}
    if problem == 'reject': p['reason'] = '排除4-0，备选2-0。'
    if problem == 'missing': del p['market_quotes']['total_goals']['6']
    if problem == 'unsupported': p['market_quotes']['handicap']['away_cover'] = 1.7
    if problem == 'short': p['adaptive_lines']['context']['teams']['home']['short_turnaround'] = True
    if problem == 'conflict': p['adaptive_lines']['context']['gaps'].append('away_standings_conflict')
    if problem == 'point': p['market_quotes']['total_goals']['3'] = 3.05
    if problem == 'thin': p['joint_matrix_audit']['matrix'][4][0] = 0
    if problem == 'no_reason': p['risk_score_candidates'][0]['reason'] = '9.0'
    if problem == 'twice': p['score_scenarios']['selection'] = 'reviewed_challenger'
    assert run(p)['action'] == 'keep' and p['predicted_score'] == '3-0'


def test_extreme_tail_mirror_and_competing_concession(rows):
    p = fixture(rows, '摩纳哥')
    p['linked_markets']['home_handicap'] = 3
    q = p['market_quotes']
    q['handicap']['home_cover'], q['handicap']['away_cover'] = 2.75, 1.94
    q['correct_score']['负其他'] = 3.25
    t = p['adaptive_lines']['context']['table']
    t['away'], t['home'] = t['home'], t['away']
    m = p['joint_matrix_audit']
    m['matrix'] = list(map(list, zip(*m['matrix'])))
    other = deepcopy(p)
    assert run(p)['chosen'] == '0-6' and p['final_direction'] == 'away'
    other['joint_matrix_audit']['matrix'][1][5] = .12
    assert run(other)['chosen'] == '1-5' and other['btts'] == 'yes'


def test_tail_needs_team_support_or_structured_reason_and_group_quote(rows):
    p = fixture(rows, '摩纳哥')
    p['adaptive_lines']['context']['table'] = {}
    p['risk_score_candidates'] = []
    assert run(p)['action'] == 'keep'
    p = fixture(rows, '摩纳哥')
    del p['market_quotes']['correct_score']['胜其他']
    assert run(p)['action'] == 'keep'
    p = fixture(rows, '摩纳哥')
    p['is_abstain'] = True
    old = deepcopy(p)
    apply_transitions(p)
    assert p == old


def draw_case(rows, line=-1, price=10):
    p = fixture(rows)
    p['linked_markets']['home_handicap'] = line
    q = p['market_quotes']
    q['result'] = {'home':2.75,'draw':3.50,'away':2.4}
    q['correct_score']['2-2'] = price
    q['handicap'] = dict(home_cover=3.8 if line < 0 else 1.55, draw=4.1, away_cover=1.55 if line < 0 else 3.8)
    q['total_goals']['4'] = 4.0
    p['joint_matrix_audit']['matrix'][2][2] = .10
    p['risk_score_candidates'] = [{'score':'2-2','reason':'双方互攻，有追平路径'}]
    p['reason'] = '有平局反证。'
    p['reading_summary'] = {}
    return p


def asian(rows, line=-1):
    row = deepcopy(rows['亚特兰大'])
    stamp = row['analysis_cutoff']
    row['international_lines'] = dict(source='the_odds_api', source_url='https://example.org/lines',
        event_id='fixture', captured_at=stamp, **{k:row[k] for k in ('home_team','away_team','league','kickoff_at')},
        quotes=[dict(bookmaker='X',market='totals',point=3,prices=dict(over=1.8,under=2.0),last_update=stamp),
                dict(bookmaker='X',market='spreads',point=line*.5,prices=dict(home=1.9,away=1.9),last_update=stamp)])
    return confirmed(row, parse_time(stamp))


@pytest.mark.parametrize('line,settled', [(-1,'让负'), (1,'让胜')])
def test_draw_small_sample_and_asian_routes(rows,line,settled):
    p = draw_case(rows,line,9.99)
    a = run(p)
    assert a['chosen'] == '2-2' and a['comparisons'][0]['handicap'] == settled
    assert not a['asian_books'] and p['final_direction'] == 'draw'
    assert run(draw_case(rows,line,10))['action'] == 'keep'
    p = draw_case(rows,line,13)
    p['market_quotes']['total_goals']['4'] = 5.25
    p['risk_score_candidates'] = []
    p['international_lines'] = asian(rows,line)
    assert run(p)['asian_books'] == ['X'] and p['predicted_score'] == '2-2'


@pytest.mark.parametrize('problem',['stale','future','different','wrong_sign','not_three','under','no_draw','outside','conflicting'])
def test_no_synthetic_or_stale_asian_corroboration(rows,problem):
    p = draw_case(rows)
    p['international_lines'] = asian(rows)
    quotes = p['international_lines']['quotes']
    a, b = quotes
    if problem == 'stale': a['last_update'] = '2020-01-01T00:00:00Z'
    if problem == 'future': b['last_update'] = '2030-01-01T00:00:00Z'
    if problem == 'different': a['bookmaker'] = 'Y'
    if problem == 'wrong_sign': b['point'] = .5
    if problem == 'not_three': a['point'] = 3.25
    if problem == 'under': a['prices']['under'] = 1.7
    if problem == 'no_draw': p['market_quotes']['result'] = {}
    if problem == 'outside': p['market_quotes']['total_goals']['4'] = 5.26
    if problem == 'conflicting': quotes.extend([{**a,'bookmaker':'Y','prices':{'over':2,'under':1.8}},{**b,'bookmaker':'Y'}])
    assert run(p)['action'] == 'keep'


def test_peak_cannot_skip_two_bands_or_reinstate_veto(rows):
    p = fixture(rows)
    p['adaptive_lines']['goal_ladder'] = {'peak_hits':['5']}
    p['market_quotes']['total_goals']['5'] = 3.6
    p['joint_matrix_audit']['matrix'][4][1] = .12
    p['market_quotes']['total_goals']['4'] = 5.6
    assert run(p)['action'] == 'keep'


def test_report_has_same_denominator_and_charges_both_losses():
    pairs = [dict(before='1-0',after='2-2',actual=s,before_top=['1-0'],after_top=['2-2'])
             for s in ['1-0','2-2','0-0']]
    m = metrics(pairs)
    assert (m['n'], m['gained'], m['lost'], m['direction_gained'], m['direction_lost']) == (3,1,1,2,1)
