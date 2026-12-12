import copy

import pytest

from scripts.secondary_score import VERSION, count_case, empty_counts, qualifies, register_comparison, side_candidates
from scripts.replay_secondary import replay
from test_score_policy import market
from test_single_pass import predict


def example():
    return {'predicted_score':'2-0', 'gpt_score':'2-0', 'reason':'次选1-1，防主队被追平。',
            'top3':[{'score':'2-0','logic':'主线'}, {'score':'1-1','logic':'双方均有进球机会'}],
            'risk_score_candidates':[{'score':'1-1','reason':'落后方有追平路径'}],
            'analysis_cutoff':'2026-12-01T12:00:00Z', 'recommendation_tier':'D',
            'recommendation':{'tier':'D','is_recommended':False},
            'score_scenarios':{'policy':'joint-refine-v30', 'gpt':'2-0', 'primary':'2-0',
                               'selection':'gpt','challenger':{'score':'1-1','reviewed':True}}}


QUOTES = {'correct_score':{'2-0':7, '1-1':7}, 'total_goals':{'2':3.5}}


def feedback():
    counts = empty_counts()
    counts['referee_text'].update(samples=18, gained=6, lost=0, direction_gained=7, direction_lost=1)
    return {'scope':'strict_forward','policy':'joint-refine-v30','as_of':'2026-12-01T11:55:00Z',
            'secondary_comparison':{'version':VERSION,'counts':counts}}


def test_only_a_selected_priced_and_uniquely_endorsed_score_is_eligible():
    pred = example()
    assert set(side_candidates(pred, QUOTES)) == {'referee_text','reviewed_risk'}
    assert 'referee_text' not in side_candidates({**pred,'reason':'1-1报价7'},QUOTES)
    assert 'referee_text' not in side_candidates({**pred,'reason':'候选举例：1-0、1-1'},QUOTES)
    assert not side_candidates({**pred,'reason':'原次选1-1。现排除1-1。'}, QUOTES)
    assert not side_candidates(pred, {**QUOTES, 'total_goals':{}})
    pred['top3'].append({'score':'0-0','logic':'双方哑火'})
    quotes = {'correct_score':{**QUOTES['correct_score'],'0-0':12},'total_goals':{'0':12,'2':3.5}}
    assert 'referee_text' not in side_candidates({**pred,'reason':'次选1-1；另一个次选0-0。'},quotes)
    assert side_candidates({**pred,'reason':'主队攻击偏弱；防平0-0。'},quotes)['referee_text']['score'] == '0-0'


@pytest.mark.parametrize('change',[
    {'scope':'retrospective'}, {'policy':'old'}, {'as_of':'2026-12-01T12:01:00Z'},
    {'secondary_comparison':{}}, {'secondary_comparison':{'version':'old','counts':{}}}
])
def test_only_previous_compatible_settlements_can_promote(change):
    pred = example()
    register_comparison(pred, QUOTES, {**feedback(), **change})
    assert pred['predicted_score'] == '2-0' and not pred['score_scenarios']['secondary_review']['selected_method']


def test_single_score_pairing_and_no_grade_upgrade_even_when_promoted():
    pred = example()
    proposals = side_candidates(pred, QUOTES)
    counts = empty_counts()
    for actual in ('1-1','2-0','1-2'):
        count_case(counts,'2-0',proposals,actual)
    assert counts['referee_text'] == dict(samples=3,gained=1,lost=1,direction_gained=1,direction_lost=1)
    positive = feedback()['secondary_comparison']['counts']['referee_text']
    assert qualifies(positive) and not qualifies({**positive, 'gained':5})
    assert not qualifies({**positive,'direction_lost':8})
    register_comparison(pred, QUOTES, feedback())
    assert pred['predicted_score'] == pred['predicted_label'] == pred['top3'][0]['score'] == '1-1'
    assert pred['score_scenarios']['primary'] == '1-1' and pred['score_scenarios']['challenger'] is None
    assert pred['gpt_score'] == '2-0' and pred['score_scenarios']['secondary_review']['baseline'] == '2-0'
    assert pred['recommendation_tier'] == 'D' and not pred['recommend_gate_pass']
    assert pred['final_direction'] == 'draw' and pred['expected_total_goals'] == 2
    frozen = copy.deepcopy(pred)
    register_comparison(pred, QUOTES, feedback())
    assert pred == frozen


def test_normal_frontend_adapter_syncs_a_real_promotion_and_keeps_gpt_attribution():
    answer = {**example(),'analysis_policy':'score-first-v30','match':1,'final_direction':'home',
              'recommendation':{'tier':'D','is_recommended':False,'bet_action':'observe'}}
    match = {**market(),'analysis_cutoff':answer['analysis_cutoff'],'forward_score_review':feedback(),
             'captured_at':'2026-12-01T11:55:00Z','kickoff_at':'2026-12-01T18:00:00Z','w20':7,'s11':7,'a2':3.5}
    pred = predict.adapt_ai_to_frontend(answer,match)
    assert pred['score_scenarios']['secondary_review']['selected_method'] == 'referee_text'
    assert pred['score_refine_audit']['final_score'] == '1-1'
    assert pred['score_refine_audit']['before_secondary']['final_score'] == '2-0'
    assert pred['final_referee_score'] == pred['gpt_score'] == '2-0'
    assert pred['predicted_score'] == pred['elite_frontend']['recommendation_card']['predicted_score'] == '1-1'
    assert pred['top_score_candidates'][0][0] == '1-1' and pred['top3'][0]['score'] == '1-1'
    assert next(r['score'] for r in pred['candidate_market_paths'] if '主线' in r['roles']) == '1-1'
    assert pred['result'] == '平局' and not pred['recommend_gate_pass']


def test_replay_never_uses_a_result_first_observed_after_a_later_lock():
    games, entries = [], []
    for i in range(8):
        day = i + 1
        lock = f'2026-12-{day:02}T10:00:00Z'
        kickoff = f'2026-12-{day:02}T12:00:00Z'
        observed = f'2026-12-{day:02}T15:00:00Z' if i != 5 else '2026-12-08T10:00:00Z'
        key = str(i)
        entries.append({'entry_sha256':key,'fixture_key':key,'strict_forward':True,'locked_at_utc':lock,
                        'prediction_snapshot':{'kickoff_at':kickoff,'prediction':example(),'market_quotes':QUOTES}})
        games.append({'fixture_key':key,'lock_hash':key,'primary':'2-0','observed_at':observed,'actual_score':'1-1'})
    rows = replay(entries,games)
    assert rows[6]['method'] is None
    assert rows[7]['method'] == 'referee_text' and rows[7]['chosen'] == '1-1'
