"""Adversarial cases and archived prematch packets, with no provider calls."""
from copy import deepcopy
from datetime import timedelta

import pytest

from forward_ledger.scenarios import summarize
from scripts import espn_results
from scripts.adaptive_lines import rolling, style
from scripts.evidence_replay import read, replay, ROOT
from scripts.fixture_identity import parse_time
from scripts.known_form import form_index, known_form, validated_form
from scripts.research_data import markets
from scripts.review_v36 import metrics, ranked
from scripts.score_contest import adjudicate, challenge
from scripts.score_paths import goal_pressure, margin_check, price_range, screen, split_score
from scripts.score_transition import side_paths
from scripts.score_watch import audit_round
from scripts.v36_prematch_review import SNAPSHOT


@pytest.fixture(scope='module')
def monday():
    return read(SNAPSHOT)['matches']['today']


def test_signed_margins_hhad_draw_and_group_prices(monday):
    assert split_score(2, -3) is None and split_score(7, 0) is None
    assert split_score(0, 0) == '0-0' and split_score(7, -3) == '2-5'
    assert split_score(5, 1) == '3-2' and split_score(5, -1) == '2-3'
    for i, score in [(1, '2-5'), (4, '3-4')]:
        row = monday[i]
        p = row['prediction']
        q = markets(row)
        entry = dict(market_quotes=q, adaptive_lines=p['adaptive_lines'], handicap=row['give_ball'],
                     goal_pressure=goal_pressure(q['total_goals'], p['adaptive_lines']))
        reports = {k: v['report'] for k,v in p['role_reports'].items()}
        review = margin_check(entry, reports)
        cases = {x['score']: x for x in review['examples']}
        assert cases[score]['total'] == '7+' and len(cases) == len(review['examples']) <= 18
        if i == 1:
            assert cases[score]['exact_odds'] == 60 and cases[score]['handicap'] == 'away_cover'
            assert cases['3-5']['handicap'] == 'draw'
        else:
            assert cases[score]['selection'] == '负其他' and cases[score]['selection_odds'] == 28
            assert cases[score]['exact_odds'] is None and cases[score]['handicap'] == 'draw'
        assert not margin_check(entry,{})['examples']


def test_complete_prices_only_strict_thresholds_and_ties(monday):
    row = monday[0]
    prices = markets(row)['total_goals']
    assert screen(prices) == 'linked'
    for key, value in [('4',5.25), ('5',10), ('6',13), ('7+',23)]:
        assert screen({**prices,key:value}) != 'linked'
    assert screen({**prices,'6':None}) is None
    assert goal_pressure(prices, {}) == {'status':'incomplete'}
    assert price_range([.1,.1,.2,.2,.2,.1,.05,.05])['label'] is None
    low = goal_pressure({**prices,'0':9},row['prediction']['adaptive_lines'])
    assert low['zero'] and low['history'] is None
    assert not goal_pressure({**prices,'0':11},row['prediction']['adaptive_lines'])['zero']


def test_known_records_filter_time_conflicts_and_reorient_away(monday):
    row = deepcopy(monday[1]); until = parse_time(row['analysis_cutoff'])
    when = until - timedelta(days=10)
    old = dict(row, match_id='wencai:old', home_team=row['away_team'], away_team='Other',
               kickoff_at=when.isoformat(), away_id=23, home_id=30)
    e = dict(entry_sha256='hash',strict_forward=True,locked_at_utc=(when-timedelta(hours=1)).isoformat(),
             prediction_snapshot=old)
    ts = until-timedelta(hours=1)
    def get(obs, fixture=row):
        return known_form(fixture,form_index([e],{'hash':obs}),until)
    assert not get([(until,'4-1')])
    assert not get([(ts,'4-1'),(ts,'1-1')])
    assert not get([(ts,'4-1')],dict(row,away_id=77))
    assert not get([(ts,'4-1')],dict(row,league='另一赛事'))
    packet = get([(ts,'4-1'),(until,'0-2')])
    normalized = validated_form(dict(row,known_form=packet))
    record, = normalized['teams']['away']
    assert record['goals_for'] == 4 and record['goals_against'] == 1 and record['venue']=='home'
    assert not validated_form(dict(row,known_form=packet,recent_form={'away':{'matches':[{}]}}))
    assert not validated_form(dict(row,known_form=packet,analysis_cutoff=ts.isoformat()))
    history = [('old',row['source'],row['league'],when,markets(row)['total_goals'],'hash')]
    sample = rolling(row,history,{'hash':[(ts,'4-1'),(until,'0-2')]},until)
    assert sample['pressure_history']['linked']==dict(n=1,high=1,seven=0,low=0)


@pytest.mark.parametrize('veto', ['missing','rejected','short','conflict','partial','price','none'])
def test_opposing_first_requires_two_roles_and_repeatable_paths(veto):
    before, alternative = '2-1', '1-2'
    q = dict(correct_score={before:10,alternative:8},result={'home':3.1,'away':2.1,'draw':3.3},
             total_goals={str(i) if i<7 else '7+':v for i,v in enumerate([15,6,4,3.5,5,8,12,20])},
             handicap={'home_cover':3,'draw':3.2,'away_cover':1.7})
    if veto=='price':
        q['result']={}
    teams = {k:{'venue_30':style([(h,a,'league')]*3)} for k,(h,a) in [('home',(1,2)), ('away',(2,1))]}
    if veto=='missing':
        teams['away']['venue_30']=style([])
    item = dict(score=alternative,paths=side_paths(teams,alternative),quote=8,ratio=.9,baseline_ratio=.7,
                blocked='缺少交叉支持',origin='副选',selection=alternative,handicap_odds=1.7,total_odds=3.5)
    audit = dict(version='score-transition-v37',line=-1,before=[before,alternative],weight_4_plus=.45,comparisons=[item])
    reports = {'market_history':{'predicted_score':alternative}, 'context_risk':{'predicted_score':before}}
    if veto=='partial':
        del reports['context_risk']
    ignored = {alternative} if veto=='rejected' else set()
    picks = {alternative:{'trigger':'有结构化进失球证据'}}
    def caution(*args):
        return '短休' if veto=='short' else ''
    adjudicate(audit,teams,q,picks,before,ignored,['conflict'] if veto=='conflict' else [],caution)
    challenge(audit,teams,q,picks,before,ignored,reports,caution)
    assert (item.get('rule')=='confirmed_dissent' and not item['blocked']) == (veto=='none')


def test_real_risk_exchange_does_not_drop_the_third_or_consult_results(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    from scripts.review_v36 import ROUND
    raw = next(r for r in read(ROUND)['matches']['today'] if r['home_team']=='阿森纳')
    old = raw['prediction']['role_reports']['final']['report']
    top, risk = ranked(old)
    new = replay(dict(raw, actual_score='0-5',events=[{'kind':'red-card'}]),[],{},policy='score-first-v37')
    first, risks = ranked(new)
    assert first[0]=='3-2' and top[2] in risks and set(first+risks)==set(top+risk)
    assert not new['recommend_gate_pass'] and new['final_direction']=='home'
    assert new['path_review']['slots']==len(first+risks) <= 6
    assert all(v is None for v in new['direction_probs'].values())
    assert ranked(replay(raw,[],{},policy='score-first-v37'))==(first,risks)


def test_v37_only_prematch_first_locks_and_range_limits(monday,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    raw=monday[0];p=replay(raw,[],{},policy='score-first-v37')
    row=dict(raw,prediction=p)
    start=parse_time(raw['kickoff_at']); now=start+timedelta(hours=3)
    entry=dict(prediction_snapshot=row,fixture_key='one',strict_forward=True,locked_at_utc=raw['analysis_cutoff'],
               entry_sha256='e',predicted_score=p['predicted_score'])
    g=dict(row,actual_score='2-3',period='90min',published_at=now.isoformat(),source_url='https://example.org/result')
    assert summarize([entry],[g],start)['v37_first_locks']['settled']==0
    review=summarize([entry,entry],[g],now)
    x=review['v37_first_locks']
    assert x['screen_hits']==x['range_n']==x['above']==x['settled']==1
    assert x['primary']==x['range_hits']==x['risk_only']==review['v36_first_locks']['settled']==0
    p['path_review'].update(tail_gap=True,range_conflict=True)
    p.update(prematch_status='eligible',recommend_gate_pass=True)
    before=p['predicted_score']
    assert audit_round([row])['held']==1 and not p['recommend_gate_pass'] and p['predicted_score']==before


def test_group_cannot_become_a_fake_score(monkeypatch, tmp_path):
    from test_panel import row, run_engine
    async def provider(session, role, system, prompt, phase, expected):
        answer = row(1)
        if role == 'final':
            answer['predicted_score'] = '负其他'
        return 'gpt', {'predictions':[answer]}, {'ok':True, 'status':'ok'}
    answer = run_engine(monkeypatch, tmp_path, provider)([{'match':1}])[1]
    assert answer['final_direction'] == 'abstain'
    assert answer['role_reports']['final']['status']['status'] == 'invalid_exact_score'


def test_midnight_footy_and_offline_report(monkeypatch):
    event = {'id':'401938809'}
    def board(league,day):
        return [event] if day=='2026-12-18' else []
    monkeypatch.setattr(espn_results,'_board',board)
    assert espn_results.fetch_events('美职','2026-12-19')==[event]
    assert not espn_results.fetch_events('英超','2026-12-19')
    d=read('assets/review-v37.json'); rows=d['rows']
    assert len({r['id'] for r in rows})==len(rows)==d['strict']-sum(d['excluded'].values())
    for name in ('v36','v37','published'):
        assert metrics(rows,name)==d['paired'][name]
    assert all(len(r['v37']+r['after_risk'])==len(set(r['v37']+r['after_risk']))<=6 for r in rows)
    assert d['frozen']['range_hits']-d['frozen']['baseline_hits']==d['frozen']['range_gained']-d['frozen']['range_lost']
