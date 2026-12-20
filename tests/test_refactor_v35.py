from copy import deepcopy
from collections import Counter
from importlib import import_module
import pytest
from scripts.score_selector_v2 import MatchContext, select_final_score_v2, validate_score_distribution


def test_split_facade_and_mode():
    from scripts import predict
    for module, name in [('evidence_builder', 'build_evidence_packet'), ('gates', '_cap_to_observe'),
                         ('ai_panel', 'run_ai_native_web')]:
        assert getattr(predict, name) is getattr(import_module('scripts.'+module), name)
    with pytest.raises(ValueError):
        predict.require_panel_mode('fast_batch')


@pytest.mark.parametrize('direction,want', [('home','1-0'),('away','0-1'),('draw','1-1'),('unknown','1-1')])
def test_empty_scores(direction, want):
    assert select_final_score_v2({}, direction, [])[0] == want
    assert select_final_score_v2(context=MatchContext(),direction=direction,ai_candidates=[])['final_score'] == want
    assert select_final_score_v2(MatchContext(), [], '3-2')['final_score']=='3-2'


def test_diversity_is_same_direction_deterministic_and_audited():
    choices = [{'score':'2-1','logic':'original'} for _ in range(3)]
    report = select_final_score_v2(MatchContext(), choices)
    assert report['top3_candidates'][2]['score'] in ('2-0','3-1')
    assert choices[2] == {'score':'2-1','logic':'original'}
    group = [dict(predicted_score='2-1', final_direction='home',top3=deepcopy(choices)) for _ in range(10)]
    for i,p in enumerate(group):
        p['top3'][1]['score'] = ('1-0','2-0')[i%2]
    validate_score_distribution(group)
    assert Counter(p['predicted_score'] for p in group)=={'2-1':4,'1-0':3,'2-0':3}
    assert all(p['final_direction']=='home' and p['top3'][0]['score']==p['predicted_score'] for p in group)
    before=deepcopy(group);validate_score_distribution(group);assert group==before
    repeated = [dict(predicted_score='2-1',final_direction='home',ai_top3=choices) for _ in range(10)]
    validate_score_distribution(repeated)
    assert sum('collapse_mitigation' in p for p in repeated)==6
    assert max(Counter(p['predicted_score'] for p in repeated).values())<=4
    assert all(p['final_direction']=='home' and p['predicted_score'] in {'2-1','2-0','3-1'} for p in repeated)


def test_exact_cut_no_change_and_never_resurrect_panel_veto():
    group=[dict(predicted_score=s,final_direction='home') for s in ['2-1','2-1','3-0','1-0','1-0']]
    assert validate_score_distribution(group)==group and not any('collapse_mitigation' in x for x in group)
    group[2].update(predicted_score='2-1',analysis_policy='score-first-v34',top3=[{'score':'2-1'},{'score':'3-0'}],
                    score_scenarios={'transition_review':{'reviewed':True,'excluded':['3-0']}})
    validate_score_distribution(group)
    assert group[2]['predicted_score']=='2-1' and group[2]['collapse_mitigation']['action']=='review_only'


def _resolve(monkeypatch, names, **extra):
    import asyncio
    from scripts import fetch_data
    calls = []
    async def fetch(session, endpoint, params, sema):
        calls.append((endpoint,params))
        if len(calls) != 1:
            return []
        return [dict(fixture=dict(id=i,date='2099-12-20T23:00:00Z'),league=dict(id=39,season=2099),
                     teams={'home':dict(id=42,name=name), 'away':dict(id=49,name='Chelsea')})
                for i,name in enumerate(names, 12)]
    monkeypatch.setattr(fetch_data,'API_FOOTBALL_KEY','offline')
    monkeypatch.setattr(fetch_data,'async_fetch_api',fetch)
    row = dict(home_team='曼联',away_team='切尔西',league='英超',kickoff_at='2099-12-21T07:00:00+08:00',
               match_id='wencai:123')
    row.update(extra)
    m=asyncio.run(fetch_data.enrich_match_data(None, row, 0, '2099-12-21', None))
    return m, m['collection_diagnostics'][0], calls


def test_fixture_lookup_scoped_id_then_alias_then_conservative_typo(monkeypatch):
    row, report, calls = _resolve(monkeypatch,['Man Utd'],api_football_fixture_id=12)
    assert calls[0][1]=={'id':'12'} and report['match_method']=='fixture_id'
    row, report, calls = _resolve(monkeypatch,['Manchester Unitd','Man Utd'])
    assert calls[0][1]['date']=='2099-12-20' and report['match_method']=='exact'
    assert row['api_football_fixture_id']==13 and not row['home_stats']['data_available']
    row, report, calls = _resolve(monkeypatch,['Manchester Unitd'])
    assert report['match_method']=='fuzzy' and .90 <= report['candidate_similarities'][0]['home'] < 1


@pytest.mark.parametrize('names,extra,reason',[
    (['Manchester City'],{},'name_mismatch'), (['Manchester United U21'],{},'name_mismatch'),
    (['Manchester United B'],{},'name_mismatch'), (['Manchester Unitd']*2,{},'ambiguous'),
    (['Manchester United']*2,{},'ambiguous'), (['Man Utd'],{'api_football_fixture_id':99},'fixture_id_conflict'),
    (['Man Utd'],{'home_id':49},'no_compatible_fixture'), (['Man Utd'],{'season':2098},'season_conflict')])
def test_refuse_cross_binding(monkeypatch,names,extra,reason):
    row, report, calls=_resolve(monkeypatch,names,**extra)
    assert report['reason']==reason and report['match_method']=='unmatched'
    assert 'candidate_similarities' in report and len(calls)==1 and not row['home_stats']['data_available']


def test_enrich_failure_threshold(capsys):
    from scripts.fetch_data import _enrich_summary
    good = dict(home_stats={'data_available':True},away_stats={'data_available':True})
    assert not _enrich_summary([good]*7+[{}]*3)['warning']
    assert 'WARNING' not in capsys.readouterr().out
    result = _enrich_summary([good]*6+[{}]*4)
    assert result['warning'] and result['failure_rate']==.4 and 'WARNING' in capsys.readouterr().out


def test_weak_home_and_kickoff_are_auditable_without_changing_score():
    from scripts import gates
    from scripts.prematch_guard import enforce_publication_gate, parse_aware_time
    p = dict(predicted_score='2-1',final_direction='home',btts='yes',
             direction_probs={'home':49,'draw':27,'away':24},recommend_gate_pass=True,
             recommendation={'tier':'A','is_recommended':True,'bet_action':'main'})
    gates.apply_weak_home_tail_risk_protection(p)
    assert p['gate_trace']==dict(triggered=['weak_home_tail'],final_tier='D',recommend_gate_pass=False)
    assert p['gate_log'][0]['reason'] and p['gate_log'][0]['max_tier']=='D'
    assert not p['recommendation']['is_recommended'] and p['recommendation']['bet_action']=='no_bet'
    row = dict(prediction=p,kickoff_at='2099-01-01T00:00:00Z')
    for _ in range(2):
        enforce_publication_gate(row,parse_aware_time(row['kickoff_at']))
    assert p['gate_trace']['triggered']==['weak_home_tail','prematch'] and len(p['gate_log'])==2
    assert p['predicted_score']=='2-1' and p['final_direction']=='home'


@pytest.mark.parametrize('tier,recommended,want', [('S',True,True),('A',True,True),('A',False,False),
                                                   ('B',True,False),('C',False,False),('D',False,False)])
def test_display_is_separate_from_score_and_has_no_invented_edge(monkeypatch,tier,recommended,want):
    from scripts.display_policy import apply_display_policy
    monkeypatch.delenv('B_PRIMARY_SIGNAL',raising=False)
    p=dict(predicted_score='2-1', final_direction='home',recommendation={'tier':tier,'is_recommended':recommended})
    before=deepcopy(p)
    apply_display_policy(p)
    assert p['primary_signal']==('score' if want else 'direction') and p['score_display'] is want
    assert p['edge_vs_market'] is None and p['predicted_score']=='2-1'
    monkeypatch.setenv('TIERED_DISPLAY_ENABLED','false')
    assert apply_display_policy(p)==before


def test_handicap_requires_a_path_and_edge_needs_valid_independent_probabilities(monkeypatch):
    from scripts.display_policy import apply_display_policy
    monkeypatch.setenv('B_PRIMARY_SIGNAL','handicap')
    p=dict(predicted_score='1-0', final_direction='home', recommendation_tier='B',
           direction_probs=dict(home=60,draw=20,away=20),market_quotes=dict(result=dict(home=2,draw=4,away=4)))
    assert apply_display_policy(p)['primary_signal']=='direction' and p['edge_vs_market']==.1
    p.update(linked_markets=dict(home_handicap=-1),candidate_market_paths=[dict(score='1-0',handicap='draw')],
             probabilities_available=False)
    assert apply_display_policy(p)['primary_signal']=='handicap' and p['edge_vs_market'] is None


def test_run_lock_does_not_steal_or_release_another_owner(tmp_path):
    import os
    from scripts.main import RunLock
    path=tmp_path/'runs'/'lock'
    first,second = RunLock(str(path),60), RunLock(str(path),60)
    assert first.acquire() and not first.acquire()
    try:
        os.utime(path, (1,1))
        assert not second.acquire()
        second.release()
        assert path.exists()
        if os.name != 'nt':
            path.rename(path.with_suffix('.old'))
            path.write_text('replacement')
    finally:
        first.release()
    if os.name != 'nt':
        assert path.read_text()=='replacement'
    path.write_text('orphan')
    assert not second.acquire()
    os.utime(path, (1,1))
    assert second.acquire()
    second.release()
    assert not path.exists()


def test_partial_timeout_cached_and_change_of_handicap_invalidates(monkeypatch,tmp_path):
    import asyncio
    from test_panel import run_engine, predict, row
    calls=[]
    async def call(session, role, system, prompt, phase, expected):
        calls.append(role)
        if role=='context_risk':
            raise asyncio.TimeoutError
        return role,{'predictions':[row(expected[0])]}, {'ok':True,'status':'ok'}
    run=run_engine(monkeypatch,tmp_path,call)
    items=[dict(match=1,identity=dict(home_team='A',away_team='B',kickoff_at='2099-10-11T07:30:00Z'),handicap=-1)]
    p=run(items)[1]
    assert p['partial_panel'] and not p['cache_hit'] and p['final_direction']=='home'
    assert p['role_reports']['context_risk']['status']['status']=='timeout'
    cached=run(items)[1]
    assert cached['cache_hit'] and cached['partial_panel'] and len(calls)==3
    assert predict._LAST_AI_RUN_METADATA['partial_panel_matches']==1
    items[0]['handicap']=-2
    assert not run(items)[1]['cache_hit'] and len(calls)==6
    monkeypatch.setenv('AI_DISABLE_CACHE','true')
    assert not run(items)[1]['cache_hit'] and len(calls)==9


def test_panel_concentration_keeps_reports_and_updates_derived_views():
    base=dict(predicted_score='2-1',gpt_score='2-1',final_direction='home',analysis_policy='score-first-v34',
              top3=[{'score':'2-1'},{'score':'3-1'},{'score':'1-0'}], role_reports={'final':{'report':{'predicted_score':'2-1'}}},
              score_scenarios={'transition_review':{'reviewed':True,'comparisons':[{'score':'3-1','blocked':'veto'}]}},
              recommendation={'tier':'D','is_recommended':False},recommend_gate_pass=False,
              market_quotes={'result':{},'handicap':{},'total_goals':{},'correct_score':{'1-0':7}},
              linked_markets={'home_handicap':-1},elite_frontend={'old':True})
    rows=[dict(prediction=deepcopy(base)) for _ in range(5)]
    rows[0]['prediction']['official_comparison']={'line_changed':True}
    rows[1]['prediction']['recommend_gate_pass']=True
    validate_score_distribution(rows)
    assert [r['prediction']['predicted_score'] for r in rows]==['2-1','2-1','1-0','1-0','2-1']
    p=rows[2]['prediction']
    assert p['role_reports']==base['role_reports'] and p['score_refine_audit']['final_score']=='1-0'
    assert p['candidate_market_paths'][0]['score']=='1-0' and p['candidate_market_paths'][0]['handicap']=='draw'
    assert p['elite_frontend']['recommendation_card']['predicted_score']=='1-0' and p['goal_band']=='0-1'
