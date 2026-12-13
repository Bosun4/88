from datetime import timedelta

from scripts.fixture_identity import parse_time
from scripts.league_patterns import attach_league_review, compare_league, favorite, league_rows
from scripts.linked_markets import linked_markets
from scripts.research_data import markets


def test_only_an_outright_lowest_team_is_a_favorite():
    assert favorite({'home': 1.5, 'draw': 3, 'away': 4}) == 'home'
    assert favorite({'home': 3, 'draw': 3, 'away': 2}) == 'away'
    assert favorite({'home': 3, 'draw': 3.5, 'away': 3}) is None
    assert favorite({'home': 3, 'draw': 2, 'away': 4}) is None
    assert favorite({'home': 1.5, 'away': 4}) is None


def test_comparisons_filter_time_source_cups_conflicts_and_same_fixture():
    end = parse_time('2026-12-14T02:03:00+08:00')
    entries, history, obs = [], [], {}
    prices = {'0': 16, '1': 6, '2': 4, '3': 4, '4': 5, '5': 8, '6': 12, '7+': 20}
    def add(key, league, score, days=2, source='wencai', line=(2,3,4)):
        snapshot = dict(zip(('sp_home','sp_draw','sp_away'),line))
        entries.append(dict(entry_sha256=key,prediction_snapshot=snapshot))
        history.append((key,source,league,end-timedelta(days=days),prices,key))
        obs[key] = [(end,score)]
    add('a','英超','0-1')
    add('b','英超','1-1',days=90,line=(4,3,2))
    add('c','英超','0-0',line=(2,3,2))
    add('d','德甲','4-4')
    add('cup','德国杯','2-2')
    add('alt','西甲','2-1',source='other')
    add('old','英超','5-0',days=91)
    add('late','西甲','1-0')
    obs['late'] = [(end+timedelta(seconds=1),'1-0')]
    add('conflict','德甲','7-0')
    obs['conflict'].append((end,'2-2'))
    rows = league_rows(entries,history,obs,end)
    result = compare_league(rows,'wencai','英超',combination='4/6/7+')
    local, peers = result['local'], result['peers']
    assert (local['n'],local['favorites'],local['lost'],local['held'],local['draw']) == (3,2,1,1,2)
    assert local == result['same_combination'] and peers['n'] == peers['seven_plus'] == 1
    assert compare_league(rows,'wencai','英超',exclude='a')['local']['lost'] == 0
    assert compare_league(rows,'wencai','德国杯') is None
    match = dict(league='德甲', source='wencai', kickoff_at=end.isoformat(),
                 market_quotes={'total_goals':prices},league_quote_comparison={'as_of':end.isoformat(),'bands':{}})
    attach_league_review(match,rows,end)
    assert 'league_review' not in match['league_quote_comparison']
    match['kickoff_at'] = (end+timedelta(hours=2)).isoformat()
    attach_league_review(match,rows,end)
    comparison = match['league_quote_comparison']
    assert comparison['league_review']['same_combination']['n'] == 1
    assert 'previous_league_quotes' not in linked_markets(markets(match),1,comparison,end-timedelta(seconds=1))
    assert linked_markets(markets({}),1,comparison,end)['previous_league_quotes']['league_review']['same_combination'] is None
