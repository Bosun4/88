from datetime import datetime, timezone
from pathlib import Path
import json
import pytest

from forward_ledger.ledger import create_ledger_from_prediction, read_verified_entries
from forward_ledger import scenarios
from scripts.joint_refine import apply_joint_refine
from scripts.joint_score_matrix import solve_matrix
from scripts.metrics_ledger import score_channels


def test_missing_prices_leave_unquoted_outcomes_and_tail_mass():
    odds = dict(sp_home=2, sp_draw=3.3, sp_away=4, w10=8, s11=6, a2=4, a3=5,
                hhad_win=2, hhad_same=4, hhad_lose=4, give_ball='0.5')
    model = solve_matrix(odds)
    assert model['markets_used'] == ['胜平负', '正确比分']
    assert model['correct_score_mode'] == 'conditional'
    assert model['P'][0, 1] > 0.01 and model['P'][4, 4] > 0
    assert sum(model['P'].values()) == pytest.approx(1)
    assert model['expected_goals'] == round(sum((h+a)*p for (h,a),p in model['P'].items()), 2)
    assert not solve_matrix({**odds, 'sp_home': None})['available']


def test_sparse_one_market_never_supplants_gpt():
    pred = {'predicted_score':'2-1', 'final_direction':'home'}
    apply_joint_refine(pred, {'sp_home':6, 'sp_draw':5, 'sp_away':1.3})
    assert pred['predicted_score'] == '2-1'
    assert pred['score_scenarios']['challenger'] is None
    assert 'recommendation' not in pred
    assert score_channels({'predicted_score':'1-0', 'final_ai_score':'2-1'})[0] == '1-0'


def test_near_modal_reviewed_countercase_can_lead(monkeypatch):
    from scripts import joint_refine
    prices = {(h,a): 0.4/61 for h in range(8) for a in range(8)}
    prices.update({(1,0):0.21, (0,1):0.20, (2,2):0.19})
    model = {'available':True,'P':prices,'top_scores':[{'score':'1-0','prob':.21}],
             'markets_used':['胜平负','总进球','正确比分'],
             'direction_probs':{},'total_goals_curve':{},'expected_goals':3,'btts_prob':.5,
             'lambda':(1,1),'handicap_line':None,'residuals':{},'incoherence':.11,
             'correct_score_mode':'conditional','quoted_scores':{'1-0':7, '0-1':8, '2-2':10}}
    monkeypatch.setattr(joint_refine, 'solve_matrix', lambda match: model)
    p = {'predicted_score':'2-1','final_direction':'home','recommendation_tier':'A',
         'risk_score_candidates':[{'score':'0-1','reason':'反击产生客队领先'}]}
    apply_joint_refine(p,{})
    case = p['score_scenarios']
    assert case['primary'] == '0-1' and case['challenger']['score'] != '0-1'
    assert case['selection'] == 'reviewed_challenger'
    assert p['final_direction'] == 'away' and not p['recommend_gate_pass']


def test_strict_review_resolves_one_regulation_result_with_same_denominator(tmp_path, monkeypatch):
    from forward_ledger import ledger
    class LockedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025,1,1,10,tzinfo=timezone.utc)
    monkeypatch.setattr(ledger, 'datetime', LockedClock)
    row = {'match_id':'wencai:1','home_team':'阿森纳','away_team':'切尔西','league':'英超',
           'kickoff_at':'2025-01-01T15:00:00Z','prediction':{'predicted_score':'1-0',
           'score_scenarios':{'policy':scenarios.POLICY,'primary':'1-0','gpt':'2-1','challenger':{'score':'1-2'}}}}
    root = tmp_path / 'data'
    root.mkdir()
    path = root / 'predictions.json'
    path.write_text(json.dumps({'matches':[row]}), encoding='utf8')
    lock = root / 'forward_ledger.jsonl'
    create_ledger_from_prediction(path, lock)
    monkeypatch.setattr(scenarios.auto_actuals, 'fetch_csv', lambda *args: [
        {'Date':'01/01/2025','HomeTeam':'Arsenal','AwayTeam':'Chelsea','FTHG':'1','FTAG':'0'}])
    review = scenarios.collect(root)
    assert review['samples'] == 1 and review['hits'] == {'gpt':0,'primary':1,'challenger':0}
    assert review['games'][0]['lock_hash'] == read_verified_entries(lock)[0]['entry_sha256']
    result = {**row, 'period':'90min','source_url':'https://example.org/result',
              'published_at':'2025-01-01T18:00:00Z','actual_score':'1-0'}
    before = datetime(2025,1,1,17,tzinfo=timezone.utc)
    entries = read_verified_entries(lock)
    assert scenarios.summarize(entries,[result],before)['samples'] == 0
    conflict = {**result, 'actual_score':'1-1'}
    assert scenarios.summarize(entries,[result, conflict],datetime.now(timezone.utc))['pending'] == 1

def test_top4_uses_final_gated_row_even_for_independent_serialization(tmp_path):
    from scripts.main import publish_prediction_outputs
    row = {'match_id':'wencai:44','kickoff_at':'2099-12-07T10:00:00Z',
           'prediction':{'predicted_score':'2-1','recommend_gate_pass':True}}
    candidate = {**row, 'rank':1, 'prediction':dict(row['prediction'])}
    payload = {'matches':{'today':[row]},'top4':[candidate]}
    publish_prediction_outputs(str(tmp_path/'data'), '2099-12-07', 'morning', payload, datetime.now(timezone.utc))
    assert len(payload['top4']) == 1
    assert payload['top4'][0]['prediction']['published_at'] == row['prediction']['published_at']


def test_structured_scores_and_unpaired_games_use_real_denominators():
    row = {'league': '意甲', 'home_team': '拉齐奥', 'away_team': '亚特兰大',
           'kickoff_at': '2026-12-06T14:00:00Z'}
    lock = {'fixture_key': 'one', 'entry_sha256': 'original', 'strict_forward': True,
            'locked_at_utc': '2026-12-06T12:00:00Z'}
    pred = {'predicted_score': '2-1', 'reason': '曾考虑2-2', 'risk_score_candidates': ['1-2'],
            'score_scenarios': {'policy': scenarios.POLICY, 'gpt': '2-1',
                                'challenger': {'score': '2-2', 'reviewed': True}}}
    entry = {**lock, 'prediction_snapshot': {**row, 'prediction': pred}}
    missing = {**lock, 'fixture_key': 'two', 'prediction_snapshot': {**row, 'away_team': '都灵',
               'prediction': {**pred, 'score_scenarios': {'policy': scenarios.POLICY, 'gpt': '2-1'}}}}
    result = {**row, 'actual_score': '2-2', 'period': '90min', 'published_at': '2026-12-06T16:00:00Z',
              'source_url': 'https://example.org/lazio'}
    cutoff = datetime.fromisoformat(result['published_at'])
    review = scenarios.summarize([entry, missing], [result], cutoff)
    assert (review['settled'], review['pending'], review['unpaired']) == (1, 1, 1)
    assert review['hits'] == {'primary': 0, 'gpt': 0, 'challenger': 1}
    assert review['channels']['structured_risk'] == {'hits': 0, 'samples': 1}
    assert review['channels']['reviewed_challenger'] == {'hits': 1, 'samples': 1}
    assert review['channels']['ranked_alternatives'] == {'hits': 0, 'samples': 0}
    pred['top3'] = ['2-1', {'score':'0：0'}, {'score':'0-0'}, {'score':'2-2'}]
    zero = scenarios.summarize([entry], [{**result, 'actual_score':'0-0'}], cutoff)
    assert zero['games'][0]['ranked_alternatives'] == ['0-0']
    assert zero['channels']['ranked_alternatives'] == {'hits': 1, 'samples': 1}
    assert zero['channels']['structured_risk']['hits'] == zero['channels']['primary']['hits'] == 0
    pred['risk_score_candidates'].append({'score': '2-2'})
    other_result = {**result, 'away_team': '都灵', 'actual_score': '2-1'}
    review = scenarios.summarize([entry, missing], [result, other_result], cutoff)
    assert review['channels']['structured_risk'] == {'hits': 1, 'samples': 2}
    assert review['samples'] == 1 and review['channels']['primary'] == {'hits': 1, 'samples': 2}
    assert review['high_goals'] == {'samples': 2, 'actual_four_plus': 1, 'primary_four_plus': 0, 'both_four_plus': 0}


@pytest.mark.parametrize('status', ['STATUS_SECOND_HALF', 'STATUS_FINAL_AET', 'STATUS_FINAL_PEN', 'STATUS_FULL_TIME'])
def test_espn_settles_only_a_unique_full_time_home_away_pair(status):
    from scripts.espn_results import match_result
    row = {'league': '意甲', 'home_team': '拉齐奥', 'away_team': '亚特兰大', 'kickoff_at_utc': '2026-12-06T14:00:00Z'}
    stamp = '2026-12-06T16:05:00Z'
    event = {'id': '123', 'competitions': [{'date': row['kickoff_at_utc'], 'status': {'type': {'name': status, 'completed': True}},
             'competitors': [{'homeAway': 'away', 'team': {'displayName':'Atalanta'}, 'score':'2'},
                             {'homeAway': 'home', 'team': {'displayName':'Lazio'}, 'score':'1'}]}]}
    actual = match_result(row, [event], stamp)
    if status == 'STATUS_FULL_TIME':
        assert actual['actual_score'] == '1-2' and actual['period'] == '90min'
        assert match_result(row, [event, event], stamp) is None
        assert match_result({**row, 'home_team': '都灵'}, [event], stamp) is None
    else:
        assert actual is None


def test_half_time_rank_and_handicap_are_settled_from_the_first_lock_only():
    row = {'league': '杯赛', 'home_team': '甲', 'away_team': '乙', 'give_ball': -2,
           'kickoff_at': '2026-12-16T20:00:00Z', 'prediction': {'predicted_score': '3-0',
           'top3': ['3-0', {'score': '2：0'}, '2-0'], 'score_scenarios': {'policy': scenarios.POLICY, 'gpt': '3-0'}}}
    lock = {'fixture_key': 'g', 'entry_sha256': 'a', 'strict_forward': True,
            'prediction_snapshot': row, 'locked_at_utc': '2026-12-16T11:00:00Z'}
    result = {**row, 'actual_score': '2-0', 'half_time_score': '1:0', 'period': '90min',
              'source_url': 'https://example.org/game', 'published_at': '2026-12-17T06:00:00+08:00'}
    cutoff = datetime.fromisoformat(result['published_at'])
    later = {**lock, 'entry_sha256': 'b', 'prediction_snapshot': {**row, 'prediction': {
        **row['prediction'], 'predicted_score': '2-0'}}}
    report = scenarios.summarize([lock, later], [result, result], cutoff)
    assert report['settled'] == 1
    game = report['games'][0]
    assert (game['half_time_score'], game['handicap_result'], game['total_selection']) == ('1-0', 'draw', '2')
    assert game['primary'] == '3-0' and game['ranked_alternatives'] == ['2-0']
    counts = report['rank_comparison']
    assert counts['second']['alternative_hits'] == counts['one_less_same']['alternative_hits'] == 1
    assert counts['third']['samples'] == counts['one_less_shift']['samples'] == 0
    impossible = scenarios.summarize([lock], [dict(result, half_time_score='1-1')], cutoff)
    assert 'half_time_score' not in impossible['games'][0]
    assert not scenarios.summarize([lock], [dict(result, period='penalties')], cutoff)['settled']
    row['prediction']['top3'] = ['1-0','1-1','2-0']
    clipped = scenarios.summarize([lock], [result], cutoff)
    assert clipped['games'][0]['ranked_alternatives'] == ['1-0','1-1']
    assert not clipped['channels']['ranked_alternatives']['hits']


def test_referee_checks_mirror_prices_and_do_not_fabricate_unquoted_scores():
    from scripts.linked_markets import referee_comparisons
    quotes = {'correct_score': {'0-2': 6, '1-3': 9, '2-4': 26, '负其他': 12},
              'total_goals': {'0': 15, '1': 6, '2': 4, '3': 3.5, '4': 4, '5': 8, '6': 12, '7+': 18},
              'handicap': {'home_cover': 2.1, 'draw': 3.4, 'away_cover': 2.8}}
    evidence = {'market_quotes': quotes, 'handicap': {'home_goal_adjustment': 2}}
    analyst = {'context_risk': {'predicted_score': '0-3'}}
    def paths():
        checks = referee_comparisons(evidence, analyst)
        return {p['score']: p for item in checks for p in item['alternatives']}
    assert paths()['0-2']['checks'] == ['away_one_less', 'handicap_draw_shutout']
    assert paths()['0-2']['handicap'] == 'draw' and '2-4' in paths()
    quotes['total_goals']['7+'] = 23
    assert set(paths()) == {'0-2'}
    del quotes['total_goals']['2']
    assert not paths()


def test_matching_first_choices_still_compare_both_analysts_and_venue_goal_counts():
    from scripts.linked_markets import referee_comparisons
    quotes = {'correct_score': {'1-0': 7, '1-1': 6, '0-0': 10.5, '0-2': 15, '2-2': 11},
              'total_goals': {'0': 10.5, '1': 4.7, '2': 3.25, '4': 5.8}}
    day = '2026-12-16T05:00:00Z'
    recent = {'fixture_id': 1, 'kickoff_at': '2026-12-10T10:00:00Z', 'venue_side': 'home',
              'source_url': 'https://example.org/match', 'source': 'espn', 'captured_at': day,
              'goals_for': 1, 'goals_against': 0}
    late = {**recent, 'fixture_id': 2, 'venue_side': 'away', 'captured_at': '2026-12-16T07:00:00Z'}
    evidence = {'market_quotes': quotes, 'analysis_cutoff': day, 'recent_form': {
        'home': {'matches': [recent, recent]}, 'away': {'matches': [late]}}}
    reports = {'market_history': {'predicted_score': '1-1', 'top3': [{'score':'0-2','logic':'反击'}]},
               'context_risk': {'predicted_score': '1:1', 'risk_score_candidates': [{'score':'2-2','reason':'互攻'}]}}
    check, = referee_comparisons(evidence, reports)
    assert check['roles'] == ['market_history','context_risk']
    options = {v['score']: v for v in check['alternatives']}
    assert options['2-2']['checks'] == ['context_risk_risk']
    assert options['0-2']['checks'] == ['market_history_second']
    assert options['0-0']['checks'] == ['nil_nil']
    assert check['original']['venue_support']['away']['opponent_conceded'] == {'hits':0,'n':1}
    shutout = options['1-0']['venue_support']
    assert shutout['away']['scored'] is None and shutout['away']['condition'] == 'exact_zero'
    assert shutout['away']['opponent_conceded'] == shutout['home']['scored'] == {'hits':1,'n':1}
    assert options['2-2']['venue_support']['home']['scored'] == {'hits':0,'n':1}
