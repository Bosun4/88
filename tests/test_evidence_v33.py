from copy import deepcopy
import json
import pytest
from scripts.adaptive_lines import style
from scripts.evidence_replay import BATCHES, read, replay
from scripts.score_transition import apply_transitions
from scripts.score_watch import audit_round
from scripts.score_policy import VERSION
from scripts.transition_report import prepare
from test_panel import run_engine, row
from test_adaptive_v31 import fixture, NOW
from scripts.late_check import compare


@pytest.fixture(scope='module')
def records():
    return {r['home_team']:r for path in BATCHES for r in read('data/snapshots/'+path)['matches']['today']}


def setup(raw):
    p = prepare(raw, raw['analysis_cutoff'])
    p['score_scenarios'] = {'selection':'gpt', 'primary':p['predicted_score']}
    return p


def review(p):
    apply_transitions(p, full_review=True)
    return p['score_scenarios']['transition_review']


@pytest.mark.parametrize('team,expected', [('莱红牛','2-2'),('塞维利亚','3-1'),('曼城','3-1'),('阿森纳','3-1'),('阿德莱德','2-2'),('奈梅亨','3-1')])
def test_live_adapter_uses_frozen_evidence_and_only_one_promotion(records, team, expected):
    old = deepcopy(records[team])
    p = replay(old, [], {})
    assert old == records[team]
    a = p['score_scenarios']['transition_review']
    assert a['reviewed'] and a['baseline'] == p['gpt_score'] == p['final_referee_score']
    assert p['predicted_score'] == p['top3'][0]['score'] == a['chosen'] == expected
    assert p['score_refine_audit']['before_secondary']['reason'] == 'matrix_comparison_only'
    assert len(a['comparisons']) == len(set(v['score'] for v in a['comparisons']))
    assert p['expected_total_goals'] == 4 and not p['recommend_gate_pass']
    assert p['elite_frontend']['recommendation_card']['predicted_score'] == expected
    assert all(x['score'] != expected for x in p['risk_score_candidates'])
    assert all(x['prob'] is None for x in p['top3'])
    assert p['candidate_market_paths'][0]['score'] == expected
    if team == '曼城':
        assert p['candidate_market_paths'][0]['handicap'] == 'draw'
    frozen = deepcopy(p)
    review(p)
    assert p == frozen


def test_mentions_not_absences_and_short_rest_only_blocks_affected_path(records):
    p = setup(records['塞维利亚'])
    teams = p['adaptive_lines']['context']['teams']
    teams['home'].update(reported_absence_mentions=9, missing_players=[])
    teams['away']['short_turnaround'] = True
    q = deepcopy(p)
    assert review(q)['chosen'] == '3-1'
    teams['home']['missing_players'] = list('甲乙丙丁')
    teams['away']['venue_30']['goals_against'] = [0,1,2]
    a = review(p)
    assert a['reviewed'] and a['action'] == 'keep'
    assert '多人缺阵' in next(v['blocked'] for v in a['comparisons'] if v['score']=='3-1')


def test_zero_is_a_candidate_not_a_default(records):
    p = setup(records['利兹联'])
    p['reason'] = '主客均有零封记录。'
    p['reading_summary'] = {}
    p['risk_score_candidates'] = [{'score':'0-0','reason':'主客均有零封记录'}]
    p['market_quotes']['total_goals'].update({'0':9,'1':3.7,'2':2.9,'3':4.7})
    p['joint_matrix_audit']['matrix'][0][0] = .2
    p['market_quotes']['correct_score']['0-0'] = 9
    assert review(deepcopy(p))['action'] == 'keep'
    for v in p['adaptive_lines']['context']['teams'].values():
        v['venue_30'] = style([(0,0,'联赛'),(0,0,'联赛'),(1,0,'联赛')])
    q = deepcopy(p)
    assert review(q)['chosen'] == '0-0' and q['expected_total_goals'] == 0 and q['final_direction'] == 'draw'
    p['market_quotes']['total_goals']['0'] = 11
    assert review(p)['action'] == 'keep'


@pytest.mark.parametrize('problem',['rejected','veto','future','gap','conflict','price','matrix'])
def test_full_review_never_bypasses_constraints(records, problem):
    p = setup(records['塞维利亚'])
    if problem == 'rejected': p['reason'] = '明确排除3-1。'
    if problem == 'veto': p['score_scenarios']['matrix_veto'] = {'score':'3-1'}
    if problem == 'future': p['analysis_cutoff'] = '2020-01-01T00:00:00Z'
    if problem == 'gap': del p['market_quotes']['total_goals']['5']
    if problem == 'conflict': p['adaptive_lines']['context']['gaps'].append('home_standings_conflict')
    if problem == 'price': del p['market_quotes']['correct_score']['3-1']
    if problem == 'matrix': p['joint_matrix_audit']['matrix'][3][1] = float('nan')
    assert review(p)['action'] == 'keep'


def test_batch_monitor_does_not_fill_a_quota_or_count_abstentions():
    rows = [{'prediction':dict(analysis_policy=VERSION, predicted_score='2-1', gpt_score='2-1',
             prematch_status='eligible', recommend_gate_pass=True,
             score_scenarios={'transition_review':dict(reviewed=True, comparisons=[{}], weight_4_plus=value)})}
            for value in (.30,.35,.4,.42,.51,.55,.6)]
    rows[-1]['prediction']['is_abstain'] = True
    rows[-2]['prediction']['prematch_status'] = 'already_started'
    a = audit_round(rows)
    assert a['n'] == a['common'] == a['reviewed'] == 5 and a['held'] == 2 and a['warnings']
    assert all(r['prediction']['predicted_score']=='2-1' for r in rows)
    assert [r['prediction']['recommend_gate_pass'] for r in rows]==[True,True,True,False,False,True,True]


def test_three_real_role_prompts_and_plus_minus_checks(monkeypatch,tmp_path):
    packets = {}
    async def transport(session,role,system,prompt,phase,expected):
        assert '先定进球区间' in prompt and '默认答案' in prompt and '不代表应少算一球' in prompt
        packets[role] = json.loads(prompt.splitlines()[-1])
        return role, {'predictions':[row(1)]}, {'ok':True,'status':'ok'}
    from scripts.score_policy import build_evidence
    from test_single_pass import predict
    evidence = build_evidence(predict,dict(fixture(), w31=10,w32=14,s22=12,w20=8),1)
    final = run_engine(monkeypatch,tmp_path,transport)([evidence])[1]
    assert final['analysis_policy'] == VERSION
    assert set(packets)=={'market_history','context_risk','final'}
    assert all(not packets[k]['analyst_outputs'] for k in ('market_history','context_risk'))
    assert len(packets['final']['evidence']['goal_duel']['adjacent']) == 7
    options = packets['final']['score_checks'][0]['alternatives']
    assert {'3-1','2-2','3-2','1-1','2-0'} <= {x['score'] for x in options}


def test_official_schedule_crosses_midnight_without_inventing_missing_games():
    from scripts.schedule_check import check, observed_rank
    from scripts.fixture_identity import parse_time
    local = dict(fixture(), match_num='周五001')
    first = dict(matchNumStr='周五001',matchDate='2030-10-12',matchTime='04:00:00',businessDate='2030-10-11',
                 homeTeamAbbName='国际米兰',awayTeamAbbName='AC米兰',leagueAbbName='意甲',homeRank='[意甲3]',awayRank='[意甲5]')
    missing = dict(first, matchNumStr='周五002',homeTeamAbbName='客场队乙')
    report = check([local], '2030-10-11', [first,missing,dict(first,businessDate='2030-10-12')], parse_time(local['captured_at']))
    assert report['matched']==1 and len(report['missing'])==1 and report['missing'][0]['match_num']=='周五002'
    assert observed_rank(local)['home']==3
    assert not observed_rank(dict(local,home_team='不同球队'))
    assert not observed_rank(dict(local,analysis_cutoff='2030-10-11T16:59:00Z'))
    assert check([local], '2030-10-11', [first,first], parse_time(local['captured_at']))['conflicts']==['周五001']


def test_late_shift_needs_full_prices_and_preserves_early():
    early = fixture()
    before = deepcopy(early)
    last = {**early,'captured_at':'2030-10-11T19:00:00Z','a4':3.72}
    x,y = compare(early,last,NOW)['goal_shift']['four_plus']
    assert y > x and early == before
    del last['a6']
    assert compare(early,last,NOW)['goal_shift'] is None
