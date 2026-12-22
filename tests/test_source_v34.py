"""End-to-end source, cutoff, decision and first-lock contracts."""
import asyncio
from copy import deepcopy
import json
import pytest
from scripts.adaptive_lines import style
from scripts.espn_table import bind, confirmed_table
from scripts.evidence_replay import BATCHES, read, replay
from scripts.fixture_identity import parse_time
from scripts.history_import import fetch_public, normalize_official, resolve
from scripts.research_data import ResearchStore, MARKETS, SCORES, markets, sourced_evidence
from scripts.schedule_check import check
from scripts.score_policy import build_evidence
from scripts.score_transition import side_paths, path_objection
from scripts.sporttery import complete_schedule, observation
from forward_ledger.ledger import create_ledger_from_prediction, read_verified_entries
from test_panel import run_engine, row
from test_single_pass import predict

DAY = '2030-10-11'
NOW = parse_time('2030-10-11T16:00:00Z')


def packet():
    stamp = dict(updateDate=DAY,updateTime='22:05:00')
    prices = dict(stamp,h=2,d=3,a=4)
    crs = {f's0{k[0]}s0{k[2]}':12 for k in SCORES}
    crs.update(stamp,s1sh=40,s1sd=60,s1sa=80)
    return dict(matchDate='2030-10-12',matchTime='04:00:00',businessDate=DAY, matchStatus='Selling',
                sellStatus='2',matchId=234,matchNumStr='周五001',homeTeamAbbName='A',awayTeamAbbName='B',
                leagueAbbName='英超',had=prices,hhad=dict(prices,goalLine='-1'),crs=crs,
                ttg=dict(stamp,**{f's{i}':v for i,v in enumerate([12,5,3,3.4,5,8,12,20])}),
                hafu=dict(stamp,**{a+b:10 for a in 'hda' for b in 'hda'}))


def table():
    def entry(team,n):
        return {'team':{'id':team}, 'stats':[dict(name=k,value=v) for k,v in
            dict(gamesPlayed=10,rank=n,points=22-n,pointsFor=15,pointsAgainst=10).items()]}
    return dict(season=dict(startDate='2030-07-01T00:00:00Z',endDate='2031-07-01T00:00:00Z',year=2030),
                children=[dict(standings=dict(entries=[entry(12,1),entry(23,8)]))])


def fixture():
    x=observation(packet(),DAY,NOW)
    x.update(espn_ids={'home':'12','away':'23'},analysis_cutoff=NOW.isoformat())
    x['espn_standings']=bind(x,x['espn_ids'],(table(),NOW.isoformat()))
    return x


def test_whole_packet_survives_three_isolated_roles(monkeypatch,tmp_path):
    x=fixture()
    evidence=build_evidence(predict,predict.normalize_match(x),1)
    assert list(map(len,evidence['market_quotes'].values()))==[3,3,31,8,9]
    assert evidence['market_quotes']['correct_score']['负其他']==80
    assert evidence['adaptive_lines']['context']['table']['away']['rank']==8
    assert evidence['market_source']['market_timestamps']['result']
    sent={}
    async def transport(session,role,system,prompt,phase,expected):
        sent[role]=json.loads(prompt.splitlines()[-1])
        return role,{'predictions':[row(1)]},{'ok':True,'status':'ok'}
    result=run_engine(monkeypatch,tmp_path,transport)([evidence])[1]
    assert result['analysis_policy']=='score-first-v37' and len(sent)==3
    assert all(len(p['evidence']['market_quotes']['correct_score'])==31 for p in sent.values())
    assert all(not sent[k]['analyst_outputs'] for k in ('market_history','context_risk'))
    assert all('margin_check' not in sent[k] for k in ('market_history','context_risk'))
    assert sent['final']['margin_check']['first'] == {'market_history': '2-1', 'context_risk': '2-1'}
    scores={c['score'] for c in sent['final']['score_checks'][0]['alternatives']}
    assert {'0-0','2-2','4-0','0-4','1-3','3-1'} <= scores


@pytest.mark.parametrize('change',['duplicate','future','partial','identity','closed','wrong_day','late'])
def test_supplement_never_guesses(change):
    g=packet()
    if change=='future':g['crs']['updateDate']='2031-01-01'
    if change=='partial':del g['crs']['s1sd']
    if change=='closed':g['matchStatus']='Close'
    if change=='wrong_day':g['matchNumStr']='周日001'
    if change=='identity':g['awayTeamAbbName']='A'
    if change=='late':g['matchDate']=DAY
    games=[g,g] if change=='duplicate' else [g]
    rows=[]
    status=complete_schedule(rows,DAY,games,NOW,check(rows,DAY,games,NOW))
    assert not rows and not status['added']


def test_supplement_and_two_source_conflict(tmp_path):
    rows=[]
    g=packet()
    status=complete_schedule(rows,DAY,[g],NOW,check(rows,DAY,[g],NOW))
    assert status['added']==['周五001'] and not status['unresolved'] and len(rows)==1
    x=dict(rows[0],match_id='wencai:8',source='wencai',give_ball=1,analysis_cutoff=NOW.isoformat())
    complete_schedule([x],DAY,[g],NOW,check([x],DAY,[g],NOW))
    ev=build_evidence(predict,predict.normalize_match(x),1)
    assert ev['official_comparison']['line_changed'] and ev['handicap']['home_goal_adjustment']==1
    assert 'official_handicap_conflict' in ev['adaptive_lines']['context']['gaps']
    answer=dict(row(1),analysis_policy='score-first-v34')
    p=predict.adapt_ai_to_frontend(answer,predict.normalize_match(x))
    assert not p['recommend_gate_pass'] and p['predicted_score']=='2-1'
    assert 'official_handicap_conflict' in p['recommend_gate_reasons']
    x['official_comparison']['captured_at']='2030-10-11T16:01:00Z'
    assert not sourced_evidence(x)['official_comparison']
    file,ledger=tmp_path/'test.json',tmp_path/'locks.jsonl'
    file.write_text(json.dumps([dict(v,predicted_score='1-0') for v in [rows[0],x]]))
    assert create_ledger_from_prediction(str(file),str(ledger),on_conflict='keep')==1
    assert len(read_verified_entries(ledger))==1


def test_handicap_only_and_market_clock():
    g=packet();del g['had']
    x=observation(g,DAY,NOW)
    assert x['market_type']=='handicap_only' and x['sp_home'] is None
    x['analysis_cutoff']=NOW.isoformat(); x['market_timestamps']['total_goals']='2031-01-01T00:00:00Z'
    assert not any(markets(sourced_evidence(x)).values())


@pytest.mark.parametrize('bad',['same_id','stale','late','wrong_team','future','rank','season'])
def test_no_unverified_standings(bad):
    x=fixture(); note=x['espn_standings'];assert confirmed_table(x)
    if bad=='same_id':note['espn_ids']['away']='12'
    if bad=='late':note['captured_at']=x['kickoff_at']
    if bad=='future':note['captured_at']='2030-10-11T16:05:00Z'
    if bad=='wrong_team':note['away_team']='C'
    if bad=='stale':note['end']=x['kickoff_at']
    if bad=='rank':note['table']['away']['rank']=0
    if bad=='season':x['season']=2029
    assert not confirmed_table(x)
    assert not build_evidence(predict,x,1)['adaptive_lines']['context']['table']


def test_official_history_archived_time_and_partial_retry(tmp_path,monkeypatch):
    day='2025-10-11'; captured='2025-10-12T02:00:00+00:00'
    m=dict(matchId=123,homeTeam='A',awayTeam='B',leagueNameAbbr='英超',matchDate=day,
           sectionsNo999='2:1',sectionsNo1='0:1',matchResultStatus='2',poolStatus='Payout')
    bonus=dict(matchId=123,crsList=[{'s02s01':7,'s-1sh':35,'updateDate':day,'updateTime':'08:59:00'}])
    key=(day,'英超','A','B'); moment=day+'T20:00:00+08:00'
    assert not resolve(m,{}) and not resolve(m,{key:{moment,day+'T22:00:00+08:00'}})
    assert not resolve(dict(m,matchTime='23:00:00'),{key:{moment}})
    assert not normalize_official(m,dict(bonus,matchId=234),captured,{key:{moment}})
    rows=normalize_official(m,bonus,captured,{key:{moment}})
    assert rows[0]['market_quotes']['correct_score']=={'2-1':7,'胜其他':35}
    assert rows[-1]['actual']['score']=='2-1' and rows[0]['quote_kind']=='observation'
    assert not any('actual' in r for r in normalize_official(dict(m,poolStatus='Close'),bonus,captured,{key:{moment}}))
    class Session:
        def get(self,url,params,**kwargs):
            if 'Result' in url:
                assert params['matchBeginDate']==params['matchEndDate']==day
                self.data=dict(matchResult=[m,dict(m,matchId=124,awayTeam='C')],pages=1,total=2)
            else:
                self.data={'oddsHistory':bonus}
            return self
        def json(self):return {'success':True,'value':self.data}
        def raise_for_status(self):pass
    monkeypatch.setattr('scripts.history_import.time.sleep',lambda n:None)
    db=ResearchStore(tmp_path/'research.sqlite')
    try:
        db.ingest([dict(fixture(),source='wencai',kickoff_at=moment,captured_at=day+'T09:10:00+08:00',market_timestamps={})])
        status=fetch_public(db,day,day,tmp_path/'public',Session())[0]
        assert status['status']=='partial' and status['result_records']==1 and status['unresolved']==['124']
        assert not (tmp_path/'public'/(day+'.json')).exists()
        assert db.records('quote')[-1]['collection_mode']=='retrospective'
    finally:db.close()


def test_api_rejection_is_distinct_from_failed_matching(monkeypatch):
    from scripts import fetch_data
    class Session:
        status=200
        def get(self,*args,**kwargs):return self
        async def __aenter__(self):return self
        async def __aexit__(self,*a):pass
        async def json(self):return {'errors':{'plan':'untrusted provider message','private':'ignored'}}
    monkeypatch.setattr(fetch_data,'API_FOOTBALL_KEY','test')
    data=asyncio.run(fetch_data.enrich_match_data(Session(),fixture(),0,DAY,asyncio.Semaphore(2)))
    errors=[d for d in data['collection_diagnostics'] if d['source']=='api_football']
    assert errors==[dict(source='api_football',status='provider_rejected',endpoint='/fixtures',categories=['plan'])]


def test_evidence_is_symmetric_and_one_outlier_does_not_confirm_both_sides():
    teams={k:dict(venue_30=style([(2,5,'联赛'),(1,0,'联赛')])) for k in ('home','away')}
    assert '同一场' in path_objection(side_paths(teams,'2-2'),'draw_four','1-1')
    teams['home']['venue_30']=style([])
    p=side_paths(teams,'0-4')
    assert p['home']['attack']['hits'] is None and p['away']['against']['n']==0
    assert path_objection(p,'open_play','0-2')
    assert not path_objection(p,'four','0-3')
    for k in teams:teams[k]['venue_30']=style([(2,0,'联赛'),(0,2,'联赛')])
    assert not path_objection(side_paths(teams,'2-2'),'draw_four','1-1')
    assert not path_objection(side_paths(teams,'0-0'),'low','1-1')


def test_comparisons_respect_original_times_and_preserve_v33():
    frozen={m['home_team']:m for m in read('data/snapshots/'+BATCHES[0])['matches']['today']}
    for name,former,current in [('曼城','3-1','2-1'),('莱红牛','2-2','1-1'),('塞维利亚','3-1','3-1')]:
        source=deepcopy(frozen[name]);assert replay(source,[],{})['predicted_score']==former
        new=replay(source,[],{},policy='score-first-v34')
        assert source==frozen[name] and new['predicted_score']==new['top3'][0]['score']==current
        a=new['score_scenarios']['transition_review']
        assert len(a['comparisons'])==len({c['score'] for c in a['comparisons']})
        if name=='曼城':
            rejected=next(c for c in a['comparisons'] if c['score']=='3-1')
            assert rejected['blocked'] and rejected['paths']['home']['against']=={'hits':0,'n':2}
    a=replay(frozen['水户蜀葵'],[],{},policy='score-first-v34')['score_scenarios']['transition_review']
    assert any(x['score']=='0-0' and x['blocked'] for x in a['comparisons'])
