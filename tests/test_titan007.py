from datetime import date, datetime, timezone
import json
from pathlib import Path
import pytest

from scripts import titan007 as titan
from scripts.research_data import ResearchStore, sourced_evidence
from scripts.june_direction_audit import highest

NOW = datetime(2026, 12, 31, 14, tzinfo=timezone.utc)
KICK = '2026-12-31T17:00:00+00:00'
ROW = {'league':'世界杯', 'home_team':'法国', 'away_team':'日本', 'kickoff_at':KICK, 'analysis_cutoff':NOW.isoformat()}
JS = '''var ScheduleID=123;
var MatchTime="2026,12-1,31,17,00,00";
var matchname_cn="世界杯";
var hometeam_cn="法国";
var guestteam_cn="日本";
var game=Array("281|7|Bet 365|1.2|5|7|0|0|0|0|1.5|3.5|4.5|0|0|0|0|0|0|0");
var gameDetail=Array("7^1.5|3.5|4.5|12-31 19:30||||2026;1.3|4|5|12-31 10:00||||2026;1.2|5|7|01-01 02:00||||2027;");
'''


def page(day, *, final=False, sid='123', status='完'):
    cells = ['<span>世界杯</span>', '1日01:00' if final else '1-1 01:00',
             status if final else '', '<span>[2]</span>法国(中)', '2-0' if final else '-',
             '日本<span>[6]</span>', '0-0']
    return f'<title>{day:%Y年%m月%d日}足球</title><tr sId="{sid}">' + ''.join(f'<td>{v}</td>' for v in cells) + '</tr>'


def source(url, encoding):
    if url.endswith('.js'):
        return JS
    d = datetime.strptime(url.split('_')[-1][:8], '%Y%m%d').date()
    return page(d, final='Over_' in url)


def test_provider_join_preserves_prices_and_times_across_new_year():
    row = dict(ROW, sp_home=2.1)
    titan.attach_titan([row], now=lambda: NOW, read=source)
    quote = row['titan_1x2']
    assert quote['fixture_id'] == '123' and quote['captured_at'] == NOW.isoformat()
    assert row['sp_home'] == 2.1
    company, = quote['quotes']
    assert company['home'] == 1.5
    assert [v['home'] for v in company['history']] == [1.3, 1.5]
    assert sourced_evidence(row)['titan_1x2'] == quote
    company['history'].append({'home': 9, 'draw': 9, 'away': 9, 'quoted_at': KICK})
    assert len(sourced_evidence(row)['titan_1x2']['quotes'][0]['history']) == 2
    for change in ({'analysis_cutoff':'2026-12-31T13:59:00Z'}, {'away_team':'德国'}):
        assert 'titan_1x2' not in sourced_evidence({**row, **change})


def test_mismatch_rejection_and_unavailability():
    for bad in (JS.replace('ScheduleID=123','ScheduleID=234'), JS.replace('guestteam_cn="日本"','guestteam_cn="法国"'),
                JS.replace(',17,00,00',',18,00,00'), JS.replace('1.5|3.5|4.5|0','nan|3.5|4.5|0')):
        row = dict(ROW)
        titan.attach_titan([row], now=lambda: NOW, read=lambda u,e: bad if u.endswith('.js') else source(u,e))
        assert 'titan_1x2' not in row and row['collection_diagnostics'][-1]['status'] == 'odds_unavailable'
    row = dict(ROW)
    titan.attach_titan([row], now=lambda: NOW, read=lambda *_: '<html>no data</html>')
    assert row['collection_diagnostics'][-1]['schedule_errors'] == ['unexpected_schedule_date']
    row = dict(ROW)
    clock = iter((NOW, datetime.fromisoformat(KICK)))
    titan.attach_titan([row], now=lambda: next(clock), read=source)
    assert 'titan_1x2' not in row and row['collection_diagnostics'][-1]['status'] == 'kickoff_passed'


def test_results_require_final_score_and_unique_event():
    results, _ = titan.completed_results([dict(ROW, home_id=3)], read=source)
    assert [(r['actual_score'], r['period'], r['home_id']) for r in results] == [('2-0', '90min', 3)]
    for bad in ('加时','点球','中断'):
        assert titan.completed_results([ROW], read=lambda u,e: source(u,e).replace('完',bad))[0] == []
    assert titan.completed_results([ROW], read=lambda u,e: source(u,e)+source(u,e).replace('sId="123"','sId="124"'))[0] == []
    assert titan.completed_results([{**ROW,'kickoff_at':'2026-12-31T17:15:00Z'}], read=source)[0] == []
    with pytest.raises(ValueError):
        titan.parse_page(page(date(2026,12,31)),date(2027,1,1))


def test_archived_band_uses_highest_direction_percentage():
    assert highest({'home_win_pct':62,'draw_pct':24,'away_win_pct':14,'confidence':41}) == 62
    assert highest({'confidence':65}) is None
    assert highest({'home_win_pct':60,'draw_pct':25,'away_win_pct':12}) == 60


def test_june_backfill_is_idempotent_and_unavailable_to_june_forecasts(tmp_path):
    reports = Path(__file__).resolve().parents[1] / 'reports'
    source = reports / 'june-2026-verified-fixtures.json'
    fixtures = json.loads(source.read_bytes())['matches']
    assert len({f['match_id'] for f in fixtures}) == len(fixtures) == 100
    store = ResearchStore(tmp_path / 'history.sqlite')
    try:
        imported = store.import_file(source)
        assert (imported['result_records'], imported['quote_records']) == (100, 382)
        assert store.import_file(source)['cached']
        assert store.similar(fixtures[0], titan.parse_time('2026-06-30T23:59:59+08:00'))['sample_count'] == 0
        assert store.similar(fixtures[0], titan.parse_time('2026-12-12T00:00:00+08:00'))['sample_count'] > 0
        assert store.coverage()['official_opening_records'] == 0
    finally:
        store.close()
    cases = json.loads((reports / 'june-2026-cohort-prices.json').read_bytes())
    assert len(cases) == 5
    for case in cases:
        archive = case['retrospective_prices']
        cutoff = titan.parse_time(case['published_at'])
        assert titan.parse_time(archive['retrieved_at']) > cutoff
        assert len({c['bookmaker'] for c in archive['bookmakers']}) == 4
        for company in archive['bookmakers']:
            assert company['history'] and all(titan.parse_time(q['quoted_at']) < cutoff for q in company['history'])
