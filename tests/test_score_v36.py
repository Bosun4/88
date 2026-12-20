from copy import deepcopy
from datetime import datetime, timezone
import pytest

from scripts.evidence_replay import read, ROOT, replay
from scripts.review_v36 import ROUND, normalize_summary, metrics
from scripts.score_selector_v2 import validate_score_distribution
from scripts.market_lens import market_lens
from scripts.research_data import sourced_evidence, markets
from scripts.score_contest import adjudicate
from scripts.secondary_score import outcome
from forward_ledger.scenarios import summarize


@pytest.fixture(scope='module')
def weekend():
    return {m['home_team']:m for m in read(ROUND)['matches']['today']}


def play(row):
    return replay(row, [], {}, policy='score-first-v36')


def test_real_competition_protects_original_and_promotes_only_priced_risk(weekend, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    p = play(weekend['诺丁汉'])
    assert p['predicted_score']==p['gpt_score']=='2-1'
    review = p['score_scenarios']['transition_review']
    assert any(x['score']=='1-0' and '至少两次' in x['blocked'] for x in review['comparisons'])
    row = deepcopy(weekend['阿森纳'])
    original = deepcopy(row)
    p = play(row)
    assert row==original
    assert p['gpt_score']=='2-1' and p['predicted_score']=='3-2' and p['final_direction']=='home'
    assert p['score_scenarios']['transition_review']['origin']=='风险'
    assert p['top3'][0]['score']=='3-2' and p['top3'][1]['score']=='2-1'
    assert all(x['score']!='3-2' for x in p['risk_score_candidates'])
    assert not p['recommend_gate_pass'] and p['top_score_candidates'][0]==('3-2',None)
    assert p['market_lens']['public']['tracks_price'] and p['market_lens']['asian']
    row.update(actual_score='1-1', actual={'score':'1-1'}, events=[{'type':'red-card'}])
    assert play(row)['predicted_score']=='3-2'
    row['w32']=None
    row['v2_odds_dict'].pop('w32',None)
    assert play(row)['predicted_score']=='2-1'


@pytest.mark.parametrize('kind',['conflict','rejected','no_risk','threshold','incomplete','future'])
def test_high_tail_does_not_bypass_evidence(weekend, kind, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    row = deepcopy(weekend['阿森纳'])
    final = row['prediction']['role_reports']['final']['report']
    if kind=='conflict':
        row['espn_standings']['table']['home']['points']+=1
        row['espn_standings']['table']['home']['rank']+=1
    if kind=='rejected':
        final['reason']='明确排除3-2。'
    if kind=='no_risk':
        final['risk_score_candidates']=[]
    if kind=='threshold':
        row['a7']=23
    if kind=='incomplete':
        row['a6']=None
        row['v2_odds_dict'].pop('a6',None)
    if kind=='future':
        row['recent_form']['home']['matches'][0]['captured_at']='2030-01-01T00:00:00Z'
    assert play(row)['predicted_score']=='2-1'


def test_pair_second_delta_and_veto():
    q=dict(correct_score={'3-1':12,'2-1':9},result={'home':1.5},total_goals={'3':3.2,'4':5,'5':10,'6':15,'7+':30},
           handicap={'home_cover':2.2,'draw':2.0})
    teams={s:{'venue_30':{'n':3,'four_plus':1}} for s in ('home','away')}
    paths={s:dict(status='supported',distinct_matches=2) for s in teams}
    item=dict(score='2-1',paths=paths,blocked='矩阵支持不足',selection='2-1',quote=9,ratio=.9,baseline_ratio=.7,
              origin='副选',handicap_odds=2.0,total_odds=3.2)
    for x,excluded,conflict,expected in [(item,set(),[],True),(item,{'2-1'},[],False),
            (item,set(),['official_handicap_conflict'],False),(dict(item,score='1-2'),set(),[],False)]:
        a=dict(line=-1,before=['3-1',x['score']],weight_4_plus=.2,comparisons=[deepcopy(x)])
        adjudicate(a,teams,q,{'2-1':{'trigger':'复核净胜一球'}},'3-1',excluded,conflict,lambda *_:'')
        assert (a['comparisons'][0].get('rule')=='paired_second') is expected


def test_no_batch_quota():
    rows=[dict(analysis_policy='score-first-v36',predicted_score='2-1',final_direction='home',
               top3=[{'score':'2-1'},{'score':'1-0'}],score_scenarios={'transition_review':{'reviewed':True}}) for _ in range(10)]
    validate_score_distribution(rows[:1])
    assert 'collapse_mitigation' not in rows[0]
    validate_score_distribution(rows)
    assert all(x['predicted_score']=='2-1' and x['collapse_mitigation']['action']=='review_only' for x in rows)


def test_no_kelly_without_valid_independent_quotes(weekend):
    row=deepcopy(weekend['阿森纳'])
    row['titan_1x2']=None
    quotes=markets(row)
    row['international_lines']['captured_at']='2032-01-01T00:00:00Z'
    lens=market_lens(sourced_evidence(row),quotes)
    assert lens['external'] is None and not lens['asian']
    row=deepcopy(weekend['阿森纳'])
    row['vote']['win']='NaN'
    row=sourced_evidence(row)
    lens=market_lens(row,{**quotes,'result':{}})
    assert lens['external']['kelly_index'] is None and lens['public'] is None
    assert market_lens(row,quotes)['public'] is None
    lines=row['international_lines']['quotes']
    for q in lines:
        if q['market']=='totals': q['bookmaker']='different'
    assert market_lens(row,quotes)['asian']==[]


def test_penalties_never_replace_regulation_score(weekend):
    row=weekend['里昂']
    e={**row,'strict_forward':True,'fixture_key':'test','entry_sha256':'abc','locked_at_utc':row['analysis_cutoff']}
    def team(side,name,counts):
        return dict(team={'displayName':name,'id':row['espn_ids'][side]},score='2',homeAway=side,
                    linescores=[{'displayValue':str(v)} for v in counts])
    game=dict(id='1',date=row['kickoff_at'],status={'type':{'name':'STATUS_FINAL_PEN','completed':True}},
              competitors=[team('home','Lyon',[2,0,0,0,4]),team('away','AS Nancy Lorraine',[1,1,0,0,1])])
    packet=dict(observed='2026-12-20T17:00:00Z',url='https://site.api.espn.com/apis/site/v2/sports/soccer/fra.coupe_de_france/summary?event=1',
                summary={'header':dict(id='1',competitions=[game],league={'slug':'fra.coupe_de_france'}),'boxscore':{'teams':[]}})
    result=normalize_summary(row,e,packet)
    assert result['actual_score']=='2-2' and result['half_time_score']=='2-1'
    game['competitors'][0]['team']['id']='999999'
    with pytest.raises(ValueError):normalize_summary(row,e,packet)


def test_v36_only_first_lock_metrics_and_no_future(weekend,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    raw=weekend['阿森纳'];p=play(raw)
    row={**raw,'prediction':p}
    entry=dict(prediction_snapshot=row,fixture_key='one',strict_forward=True,locked_at_utc=raw['analysis_cutoff'],
               entry_sha256='hash',predicted_score='3-2')
    game=dict(row,actual_score='3-2',period='90min',published_at='2026-12-20T18:30:00Z',source_url='https://example.org/1')
    def stats(score,at=19):
        return summarize([entry,entry],[dict(game,actual_score=score)],datetime(2026,12,20,at,tzinfo=timezone.utc))['v36_first_locks']
    assert stats('3-2',18)['settled']==0
    assert stats('3-2')['gained']==stats('3-2')['from_risk']==stats('3-2')['detected']==1
    assert stats('2-1')['lost']==stats('2-1')['second']==1
    assert stats('0-1')['lost']==stats('0-1')['gained']==0
    p['analysis_policy']='score-first-v34'
    assert stats('3-2')['settled']==0


def test_review_denominators():
    doc=read('assets/review-v36.json')
    assert len({r['id'] for r in doc['historical']})==len(doc['historical'])
    assert not {r['id'] for r in doc['historical']} & {r['id'] for r in doc['rows']}
    for name in ('v34','v36'):
        assert metrics(doc['rows'],name)==doc['current'][name]
        assert metrics(doc['replays'],name)==doc['controls'][name]
    assert all(outcome(r['gpt'])==outcome(r['v36'][0]) for r in doc['rows'])
    assert all('events' not in r for r in doc['rows'] if 'actual' not in r)
