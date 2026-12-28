"""Contracts for the December source gaps and the bounded final-only checks."""
from copy import deepcopy
from datetime import timedelta

import pytest

from scripts import espn_context, titan007
from scripts.espn_prematch import confirmed, parse_summary
from scripts.fixture_identity import parse_time
from scripts.late_check import compare
from scripts.research_data import sourced_evidence
from scripts.score_paths import margin_check, summarize_paths
from scripts.score_policy import build_evidence
from scripts.sporttery import observation
from test_source_v34 import DAY, NOW, packet
from test_single_pass import predict


def selling():
    return dict(packet(), sellStatus=1, poolList=[dict(poolCode=k, poolStatus='Selling')
                for k in ('HHAD','HAFU','TTG','HAD','CRS')])


def test_selling_with_status_one_requires_every_priced_pool_including_handicap_only():
    game = selling()
    assert observation(game, DAY, NOW)['sp_home'] == 2
    assert not observation(dict(game, poolList=None), DAY, NOW)
    assert not observation(dict(game, sellStatus=0), DAY, NOW)
    assert not observation(dict(game, poolList=game['poolList']*2), DAY, NOW)
    game.pop('had')
    assert not observation(game, DAY, NOW)
    game['poolList'].pop(3)
    row = observation(game, DAY, NOW)
    assert row['market_type'] == 'handicap_only' and row['sp_draw'] is None
    game['poolList'][2]['poolStatus'] = 'Closed'
    assert not observation(game, DAY, NOW)


def summary():
    row = dict(observation(selling(), DAY, NOW), home_team='悉尼FC', away_team='麦克阿瑟', league='澳超',
               espn_ids={'home':'5327','away':'19340'}, espn_event_id='401892113', analysis_cutoff=NOW.isoformat())
    teams, rosters = [], []
    for side, name in [('away','Macarthur FC'), ('home','Sydney FC')]:
        team = dict(id=row['espn_ids'][side], displayName=name)
        teams.append(dict(homeAway=side, team=team))
        players = [dict(starter=i < 11, athlete=dict(id=team['id']+str(i), displayName=side+str(i)),
                        stats=[{'text':'do not import'}]) for i in range(12)]
        rosters.append(dict(homeAway=side, team=team, formation='4-2-3-1', roster=players))
    game = dict(id='401892113', date=row['kickoff_at'], competitors=teams,
                status={'type':dict(name='STATUS_SCHEDULED', state='pre', completed=False)})
    def quote(line, price):
        return {'open':{'odds':'+900'},'close':{'line':line,'odds':price}}
    book = dict(provider={'name':'DraftKings','id':'100'}, homeTeamOdds=teams[1], awayTeamOdds=teams[0],
                moneyline=dict(home=quote('', '-125'), draw=quote('', '+240'), away=quote('', '+300')),
                pointSpread=dict(home=quote('-0.5','-120'), away=quote('+0.5','+110')),
                total=dict(over=quote('o2.5','-125'), under=quote('u2.5','+105')))
    return row, dict(header=dict(id='401892113',league={'slug':'aus.1'},competitions=[game]),
                     odds=[book],rosters=rosters,actual_score='never import')


def test_three_markets_stay_separate_and_starters_survive_evidence_compilation(monkeypatch):
    row, body = summary()
    monkeypatch.setattr(espn_context, 'fetch_events', lambda *args:[body['header']])
    monkeypatch.setattr(espn_context, 'read_summary', lambda r:parse_summary(r, body, NOW))
    espn_context.fill_missing_context([row], summaries=True, schedules=False)
    ev = build_evidence(predict, predict.normalize_match(row), 1)
    book = ev['market_lens']['observed_book']
    assert book['h2h'] == {'home':1.8, 'draw':3.4, 'away':4}
    assert book['spreads'] == {'point':-0.5,'home':1.8333,'away':2.1}
    assert book['totals'] == {'point':2.5,'over':1.8,'under':2.05}
    assert book['quoted_at'] is None and not ev['market_lens']['asian'] and not ev['international_lines']
    assert ev['result_odds'] == {'home':2,'draw':3,'away':4} and ev['handicap']['home_goal_adjustment'] == -1
    assert ev['data_quality']['confirmed_lineup'] and 'lineups_unknown' not in ev['adaptive_lines']['context']['gaps']
    assert ev['fixture_details']['espn_lineups']['home']['players'][0]['name'] == 'home0'
    assert 'home11' not in str(ev) and 'do not import' not in str(ev) and 'never import' not in str(ev)
    assert predict.normalize_match({'espn_prematch':row['espn_prematch']}).get('sp_draw') is None
    assert confirmed(row, NOW-timedelta(seconds=1)) == ({}, {})
    assert confirmed(row, NOW+timedelta(minutes=61))[0] == {}
    assert confirmed(row, parse_time(row['kickoff_at'])) == ({}, {})
    for change in ({'home_team':'其他'}, {'espn_ids':{'home':'19340','away':'5327'}}, {'espn_event_id':'123'}):
        assert confirmed({**row, **change}, NOW) == ({}, {})
    row['espn_prematch']['source_url'] = 'https://example.org/espn'
    assert confirmed(row, NOW) == ({}, {})


@pytest.mark.parametrize('problem', ['home_away','wrong_league','wrong_id','late','live','kickoff'])
def test_summary_requires_prematch_identity_and_time(problem):
    row, body = summary()
    header = body['header']
    game = header['competitions'][0]
    if problem == 'home_away':
        game['competitors'][0]['homeAway'] = 'home'
    if problem == 'wrong_league':
        header['league']['slug'] = 'por.1'
    if problem == 'wrong_id':
        game['id'] = '1'
    if problem == 'live':
        game['status']['type']['state'] = 'in'
    if problem == 'kickoff':
        game['date'] = NOW.isoformat()
    with pytest.raises(ValueError):
        parse_summary(row, body, parse_time(row['kickoff_at']) if problem=='late' else NOW)


@pytest.mark.parametrize('problem', ['duplicate','same_sign','wrong_team','nan','mixed_totals','bad_line','missing'])
def test_invalid_market_never_poison_starters(problem):
    row, body = summary()
    book, = body['odds']
    if problem == 'duplicate':
        body['odds'].append(deepcopy(book))
    if problem == 'same_sign':
        book['pointSpread']['away']['close']['line'] = '-0.5'
    if problem == 'wrong_team':
        book['homeTeamOdds'] = book['awayTeamOdds']
    if problem == 'nan':
        book['moneyline']['home']['close']['odds'] = 'NaN'
    if problem == 'mixed_totals':
        book['total']['over']['close']['line'] = 'o3.5'
    if problem == 'bad_line':
        book['total']['under']['close']['line'] = 'o2.5'
    if problem == 'missing':
        del book['total']['under']['close']
    row['espn_prematch'] = parse_summary(row, body, NOW)
    market, teams = confirmed(row, NOW)
    assert not market and len(teams['away']['players']) == 11


def test_late_review_keeps_roster_ids_separate_and_rejects_partial_or_duplicate_xis():
    row, body = summary()
    late_at = parse_time(row['kickoff_at'])-timedelta(minutes=50)
    late = dict(row, captured_at=late_at.isoformat(), espn_prematch=parse_summary(row, body, late_at))
    result = compare(row, late, late_at)
    assert len(result['late_lineup_diff']['away']['start']) == 11
    assert result['late_lineup_diff']['away']['entered'] is None and result['observed_book']['spreads']['point'] == -0.5
    assert result['lineup_source'].endswith('/summary?event=401892113')
    early = dict(row, espn_prematch=parse_summary(row, body, NOW))
    renamed = deepcopy(late)
    renamed['espn_prematch']['lineups']['home']['players'][0]['name'] = 'New spelling'
    assert compare(early, renamed, late_at)['late_lineup_diff']['home']['entered'] == []
    assert compare(early, dict(late, espn_event_id='123'), late_at) is None
    for broken in ('short','duplicate','wrong_team'):
        x = deepcopy(body)
        if broken == 'short':
            x['rosters'][0]['roster'][0]['starter'] = False
        if broken == 'duplicate':
            x['rosters'][0]['roster'][0]['athlete']['id'] = x['rosters'][1]['roster'][1]['athlete']['id']
        if broken == 'wrong_team':
            x['rosters'][0]['team'] = x['rosters'][1]['team']
        packet = sourced_evidence(dict(row, espn_prematch=parse_summary(row, x, NOW)))
        assert packet['espn_lines'] and not packet['fixture_details']['confirmed_lineup']


def test_audit_counts_only_additional_risks_and_distinguishes_goal_band_from_exact_score():
    from collections import Counter
    from scripts.audit_mainline import count_paths
    tally = Counter()
    count_paths(tally, '3-2', ['1-1', '3-2'], ['3-2'])
    count_paths(tally, '4-2', ['2-1', '3-1'], ['3-2'])
    count_paths(tally, '3-3', ['1-1'], ['2-2'])
    assert tally['ranked_exact'] == 1 and tally['risk_only_exact'] == 0
    assert tally['covered_in_ranked'] == tally['covered_in_risk_only'] == tally['absent_from_both'] == 1
    assert tally['five_plus_exact_any_slot'] == 1


def test_titan_calendar_and_side_aliases_are_scoped_to_league():
    row, _ = summary()
    d = parse_time(row['kickoff_at']).astimezone(titan007.BEIJING).date()
    event = dict(id='123', home='悉尼FC', away='麦克阿瑟FC', league='澳超', kickoff_at=row['kickoff_at'])
    pages = {d-timedelta(days=1): ([event], None), d: ([], None)}
    assert len(titan007._candidates(row, pages)) == 1
    assert not titan007._candidates(dict(row, home_team='麦克阿瑟', away_team='悉尼FC'), pages)
    event['league'] = '英超'
    assert not titan007._candidates(dict(row, league='英超'), pages)


def test_margin_stress_uses_only_live_quotes_and_reasoned_paths_without_adding_picks():
    prices = {'0':23,'1':8,'2':4.6,'3':3.6,'4':4.15,'5':6.25,'6':10,'7+':12}
    correct = {'3-1':12,'2-2':10,'4-2':24,'3-3':31,'1-3':20,'2-4':55,'1-0':7,'0-1':9}
    pressure = dict(status='ready', band='linked',zero=False)
    entry = dict(market_quotes=dict(total_goals=prices, correct_score=correct),goal_pressure=pressure,handicap=-1)
    analyst = dict(predicted_score='2-1',top3=[{'score':'2-1'},{'score':'3-1','logic':'压制'},{'score':'1-3'}],
                   risk_score_candidates=[{'score':'1-2','reason':'逆转'},{'score':'2-2','reason':'追平'}])
    original = deepcopy(analyst)
    def cases():
        return {v['score']:v for v in margin_check(entry, {'market_history':analyst})['examples']}
    paths = cases()
    assert paths['4-2']['margin'] == 2 and paths['4-2']['handicap'] == 'home_cover'
    assert paths['3-3']['exact_odds'] == 31 and '2-4' not in paths and analyst == original
    assert 'market_history:3-1' in paths['4-2']['via']
    correct.pop('4-2')
    assert '4-2' not in cases()
    prices['6'] = 13
    assert '3-3' not in cases()
    pressure.update(band='other',zero=True)
    prices['0'] = 9
    analyst = {'predicted_score':'1-1'}
    assert {'0-0','1-0','0-1'} <= cases().keys()
    pred = dict(original, goal_pressure={'band':'linked'})
    assert summarize_paths(pred)['tail_gap']
    pred['risk_score_candidates'].append({'score':'2-3'})
    assert summarize_paths(pred)['tail_only_in_risk'] and not summarize_paths(pred)['tail_gap']
    pred['top3'][2] = {'score':'3-2'}
    assert not summarize_paths(pred)['tail_only_in_risk']
