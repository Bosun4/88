from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path

import pytest

from scripts.adaptive_lines import (apply_lines, build_lines, complete_news, rolling,
                                    scan, standings, validate_text)
from scripts.fixture_identity import parse_time, fixture_key
from scripts.international import confirmed, paired, same_name
from scripts.joint_score_matrix import solve_matrix
from scripts.late_check import compare, due
from scripts.research_data import markets, sourced_evidence
from scripts.score_policy import build_evidence
from test_single_pass import predict

ROOT = Path(__file__).resolve().parents[1]
START = '2030-10-11T20:00:00Z'
STAMP = '2030-10-11T17:00:00Z'
NOW = parse_time('2030-10-11T19:05:00Z')


def fixture():
    return dict(match_id='wencai:23', source='wencai', source_url='https://edu.wencaivip.cn/matches',
                captured_at=STAMP, kickoff_at=START, analysis_cutoff=STAMP, league='意甲',
                home_team='国际米兰', away_team='AC米兰', give_ball=-1, hhad_win=2.5, hhad_same=3.5, hhad_lose=2.3,
                a0=12, a1=6, a2=3.5, a3=3, a4=4.3, a5=8.75, a6=9, a7=12,
                w21=6.5, w30=9, l12=13, s11=6, s00=12, s22=9, w40=25)


def test_only_handicap_keeps_three_real_constraints_and_mirrors():
    row = fixture()
    model = solve_matrix(row)
    assert model['available'] and model['basis']=='handicap_totals'
    assert model['markets_used']==['总进球','让球','正确比分']
    assert model['correct_score_mode']=='conditional'
    assert sum(model['P'].values()) == pytest.approx(1)
    assert model['P'][6,0] > 0
    assert not markets(row)['result']
    use = ('ttg','hhad')
    home = solve_matrix(row, use=use)
    away = solve_matrix({**row, 'give_ball':1,'hhad_win':2.3,'hhad_lose':2.5}, use=use)
    assert home['P'][2,1] == pytest.approx(away['P'][1,2],abs=1e-7)
    for bad in [{'sp_draw':3.5},{'give_ball':-1.5},{'a7':None},{'hhad_win':0}]:
        assert not solve_matrix({**row,**bad})['available']


def test_prematch_paths_and_league_table_survive_real_compiler():
    m = fixture()
    m.update(home_id=1,away_id=2,league_id=135,season=2030,api_football_fixture_id=9)
    proof = {k:m[k] for k in ('source','source_url','captured_at','season','league_id')}
    m['league_evidence']={'fixture':{**proof,'fixture_id':9,'home_id':1,'away_id':2,'kickoff_at':START,'round':'Regular Season - 7'},
        'standings':{**proof, 'groups':[[{'team':{'id':i},'rank':i,'points':16-i,'all':{'played':6}} for i in [1,2]]]}}
    m['rank']=42
    a=build_evidence(predict,m,1)['adaptive_lines']
    assert a['context']['teams']['home']['verified_table']['rank']==1
    assert a['market_type']=='handicap_only'
    assert sum(a['ranges'].values())==pytest.approx(1,abs=0.00003)
    assert [(x['score'],x['handicap_odds']) for x in a['paths']['handicap_draw'] if x['total']=='3']==[('2-1',3.5)]
    assert not any(s['total']=='4' for s in a['paths']['handicap_draw'])
    m['league_evidence']['standings']['captured_at']=START
    assert build_evidence(predict,m,1)['adaptive_lines']['context']['teams']['home']['verified_table']['rank'] is None


def test_archive_replay_does_not_count_as_an_original_pick():
    from scripts.anchor_report import report
    replay=report(ROOT)['monaco']
    assert replay['before']==['4-0','3-0','5-0']
    assert replay['after']==['4-0','3-0','6-0']
    assert replay['six']['score_odds'] is None and replay['six']['selection_odds']==3.25
    assert replay['six']['score_selection']=='胜其他' and replay['six']['total']=='6'
    assert replay['team_table']['away']['rank']==34
    assert replay['team_table']['rank_conflict']


def test_anchors_do_not_see_postcutoff_or_the_same_game_twice():
    row=fixture()
    past=NOW-timedelta(days=1)
    price=markets(row)['total_goals']
    seq=[(key,'wencai','意甲',past,price,key) for key in ['A','A','B','C',fixture_key(row)]]
    obs={'A':[(past+timedelta(hours=2),'4-1')],'B':[(NOW,'2-2')],
         'C':[(past+timedelta(hours=2),'3-1'),(past+timedelta(hours=3),'2-0')],
         fixture_key(row):[(past+timedelta(hours=2),'0-0')]}
    result=rolling(row,seq,obs,NOW)
    assert result['n']==result['league_n']==1
    assert result['bands']['4']['within']=={'n':1,'zone':1,'exact':0,'five_six':1}
    assert result['bands']['4']['exact_cut'] is None
    row['adaptive_history']=result
    assert build_lines(row,markets(row),{})['n']==0


def test_decimal_cut_has_to_survive_later_days():
    samples=[(day,p,g) for day in range(10) for p,g in [(4.15,4),(4.15,4),(4.5,1),(5.2,2)]]
    a=scan(samples,'4',5.25,'exact')
    assert a['confirmed'] and a['cut']==4.15
    b=scan([(d,p,0 if d>=7 else g) for d,p,g in samples],'4',5.25,'exact')
    assert b['cut']==a['cut'] and not b['confirmed']


def test_late_snapshot_identity_time_and_line_changes():
    first=fixture(); last={**first, 'captured_at':'2030-10-11T19:00:00Z', 'give_ball':-2, 'a4':4.05,'hhad_same':3.0}
    assert due(first,NOW)
    delta=compare(first,last,NOW)
    assert delta['line_changes']==[-1,-2] and delta['price_changes']=={'total_goals:4':[4.3,4.05]}
    assert delta['late_lineup_diff']['home']['entered'] is None
    assert compare(first,{**last,'home_team':'另一队'},NOW) is None
    assert compare(first,last,parse_time(START)) is None
    assert compare(first,{**last,'captured_at':STAMP},NOW) is None


def test_fresh_paired_foreign_lines_no_mixed_time_or_duplicate_books():
    event={'home_team':'Inter','away_team':'Milan','bookmakers':[{'key':'one','last_update':NOW.isoformat(),
        'markets':[{'key':'spreads','outcomes':[{'name':'Inter','point':-.75,'price':1.92},{'name':'Milan','point':.75,'price':1.96}]},
                   {'key':'totals','outcomes':[{'name':'Over','point':2.5,'price':1.81},{'name':'Under','point':3.5,'price':1.9}]}]}]}
    assert same_name('国际米兰','Inter','Inter Milan')
    assert not same_name('国际米兰','Inter Miami','Inter Milan')
    lines=paired(event,NOW)
    assert len(lines)==1 and lines[0]['point']==-.75
    assert not paired(event,NOW+timedelta(hours=2))
    event['bookmakers']*=2
    assert not paired(event,NOW)
    row=fixture();row['international_lines']={**row,'source':'the_odds_api','event_id':'x','captured_at':NOW.isoformat(), 'quotes':lines}
    assert confirmed(row,NOW)['quotes']==lines
    assert not confirmed(row,parse_time(STAMP))
    assert not confirmed({**row,'league':'意乙'},NOW)


def test_incomplete_news_and_wrong_league_cannot_be_used_as_evidence():
    assert complete_news('一条完整事实。后一条被截')=='一条完整事实。'
    row=fixture(); row['baseface']='欧协联第6轮主队5场积10分排第4，客队5场积7分排第9。'
    assert not standings(row)
    row.update(sp_home=1.6,sp_draw=3.5,sp_away=4.4,expert_intro='未知球员已确认受伤。',
               intelligence={'source':'wencai','source_url':row['source_url'],'captured_at':STAMP,'h_inj':'甲 受伤 乙 停赛 丙 受伤 丁 停赛'})
    proof=build_evidence(predict,row,1)
    assert not proof['adaptive_lines']['context']['match_observation']
    pred={'reason':'平局指数偏高','reading_summary':{}}
    validate_text(pred,proof)
    assert '偏高' not in pred['reason'] and '4条' in pred['reading_summary']['context']


def test_no_nested_prices_leak_to_handicap_only_and_regular_review_is_published_once(tmp_path):
    from scripts.main import publish_prediction_outputs
    row = predict.normalize_match({**fixture(), 'market_type':'handicap_only', 'sp_home':None,
        'sp_draw':None, 'sp_away':None, 'international_lines':{'prices':{'draw':3.4,'win':2.4,'lose':2.7}}})
    assert all(row[k] is None for k in ('sp_home','sp_draw','sp_away'))
    assert markets(row)['result']=={}
    review={'scope':'strict_forward','as_of':STAMP}
    row.update(forward_score_review=review, prediction={'predicted_score':'2-1','final_direction':'home',
        'is_abstain':False,'recommend_gate_pass':False,'recommendation':{'tier':'D'}})
    base=tmp_path/'data';base.mkdir()
    paths=publish_prediction_outputs(str(base),'2030-10-11','evening',{'matches':{'today':[row]}},NOW)
    for path in paths.values():
        payload=json.loads(Path(path).read_bytes())
        assert payload['forward_score_review']==review
        assert 'forward_score_review' not in payload['matches']['today'][0]
        assert payload['matches']['today'][0]['sp_draw'] is None


def test_late_lineup_not_inferred_from_incomplete_names():
    early=fixture(); t='2030-10-11T19:00:00Z'
    last={**early,'home_id':1,'away_id':2,'captured_at':t,'fixture_details':{'lineups':{
          'source':'api_football','source_url':'https://example.org/lineups','captured_at':t,
          'records':[{'team':{'id':side},'startXI':[{'player':{'id':i+100*side,'name':str(i)}} for i in range(11)]} for side in [1,2]]}}}
    evidence=compare(early,last,NOW)['late_lineup_diff']
    assert len(evidence['home']['start'])==11 and evidence['home']['entered'] is None
    last['fixture_details']['lineups']['records'][1]['startXI'].pop()
    assert compare(early,last,NOW)['late_lineup_diff']['away']['start'] is None
