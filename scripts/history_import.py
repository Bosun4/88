"""Import archived predictions or sourced JSON, optionally fetch public Sporttery history.

python -m scripts.history_import --archive data --db data/research/history.sqlite --report report.json
python -m scripts.history_import --input sourced.json --db data/research/history.sqlite
python -m scripts.history_import --public --start 2026-10-01 --end 2026-10-02 --db ...
"""
from __future__ import annotations

import argparse
import json
import time
import re
from urllib.parse import urlencode
from scripts.fixture_identity import parse_time
from scripts.sporttery import decode, MARKET_CODES
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

try:
    from .research_data import ResearchStore, quote_records, result_record
except ImportError:
    from research_data import ResearchStore, quote_records, result_record

BASE = 'https://webapi.sporttery.cn/gateway/uniform/football/'
BJ = timezone(timedelta(hours=8))


def official_time(day, clock):
    if not re.fullmatch(r'[0-9]{2}:[0-9]{2}(:[0-9]{2})?',str(clock)):
        return None
    try:
        return datetime.fromisoformat(str(day) + 'T' + str(clock)).replace(tzinfo=BJ).isoformat()
    except ValueError:
        return None


def result_params(day, page=1):
    return dict(matchBeginDate=str(day), matchEndDate=str(day), matchPage=page, matchType=1,
                pageSize=100, pageNo=page, isFix=0)


def kickoff_index(store):
    index = {}
    for item in store.records('quote'):
        row = item['identity']
        at = parse_time(row['kickoff_at'])
        if at and item['collection_mode']=='prematch' and row['source'] in ('wencai','sporttery'):
            key = (str(at.astimezone(BJ).date()), row['league'], row['home_team'], row['away_team'])
            index.setdefault(key, set()).add(at.astimezone(BJ).isoformat())
    return index


def resolve(match, index):
    day = match.get('matchDate')
    league = match.get('leagueNameAbbr') or match.get('leagueName')
    home = match.get('homeTeam') or match.get('homeTeamName')
    away = match.get('awayTeam') or match.get('awayTeamName')
    if not all((day,league,home,away)) or home==away or not str(match.get('matchId','')).isdecimal():
        return None
    times = index.get((day,league,home,away),set())
    kickoff = official_time(day, match.get('matchTime')) if match.get('matchTime') else (
        next(iter(times)) if len(times)==1 else None)
    if not kickoff or (times and kickoff not in times):
        return None
    return dict(kickoff_at=kickoff, league=league, home_team=home, away_team=away)


def normalize_official(match, bonus, captured, index=None):
    identity = resolve(match,index or {})
    if not identity or not parse_time(captured):
        return []
    for key, value in [('matchId',match['matchId']), ('homeTeamAbbName',identity['home_team']),
                       ('awayTeamAbbName',identity['away_team']), ('leagueAbbName',identity['league'])]:
        if key in bonus and str(bonus[key]) != str(value):
            return []
    identity.update(match_id='sporttery:'+str(match['matchId']),source='sporttery',season=match.get('season'),
                    captured_at=captured, give_ball=match.get('goalLine'),
                    source_url=BASE+'getFixedBonusV1.qry?clientCode=3001&matchId='+str(match['matchId']))
    rows = []
    for market, code in MARKET_CODES.items():
        for item in bonus.get(code+'List') or []:
            if not isinstance(item, dict):
                continue
            quoted = official_time(item.get('updateDate'),item.get('updateTime'))
            prices = decode(market,item)
            if not quoted or parse_time(quoted) > min(parse_time(captured),parse_time(identity['kickoff_at'])) or not prices:
                continue
            rows.append({**identity, 'quoted_at':quoted,'give_ball':item.get('goalLine') or identity['give_ball'],
                         'quote_kind':'official_opening' if item.get('isOpening') is True else 'observation',
                         'market_quotes':{market:prices}})
    modern = 'sectionsNo999' in match or 'matchResultStatus' in match or 'poolStatus' in match
    final = str(match.get('matchResultStatus'))=='2' and match.get('poolStatus')=='Payout'
    score = match.get('sectionsNo999') if modern and final else None if modern else match.get('fullFieldScore')
    if re.fullmatch(r'[0-9]{1,2}[:-][0-9]{1,2}',str(score)):
        url = BASE+'getUniformMatchResultV1.qry?'+urlencode(result_params(match['matchDate']))
        rows.append({**identity, 'actual':dict(score=score.replace(':','-'),period='90min',published_at=captured,
                                               source='sporttery',source_url=url)})
    return rows


def fetch_public(store, start, end, checkpoint_dir, session=None):
    import requests
    session = session or requests.Session()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    statuses = []
    day = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < day:
        raise ValueError('end must be on or after start')

    def get(endpoint, params):
        response = session.get(BASE + endpoint, params=params,
                               headers={'Referer': 'https://www.sporttery.cn/'}, timeout=20)
        response.raise_for_status()
        body = response.json()
        if body.get('success') is not True or not isinstance(body.get('value'), dict):
            raise ValueError('public_source_rejected_or_schema_changed')
        return body['value']

    index = kickoff_index(store)
    while day <= last:
        path = checkpoint_dir / (day.isoformat() + '.json')
        try:
            if path.exists():
                status = store.import_file(path)
                statuses.append({'date': str(day), 'status': 'cached', **status})
            else:
                data = get('getUniformMatchResultV1.qry', result_params(day))
                if not isinstance(data.get('matchResult'),list):
                    raise ValueError('match_result_schema_changed')
                games = list(data['matchResult'])
                pages = int(data.get('pages',1))
                if not 0 <= pages <= 50:
                    raise ValueError('invalid_page_count')
                for page in range(2,pages+1):
                    games.extend(get('getUniformMatchResultV1.qry',result_params(day,page))['matchResult'])
                rows, gaps, seen = [], [], set()
                for match in games:
                    key = str(match.get('matchId'))
                    if (key in seen or match.get('matchDate') != str(day) or not resolve(match,index)
                            or str(match.get('matchResultStatus'))!='2' or match.get('poolStatus')!='Payout'):
                        gaps.append(key)
                        continue
                    seen.add(key)
                    bonus = get('getFixedBonusV1.qry', {'clientCode':'3001','matchId':key})
                    if not isinstance(bonus.get('oddsHistory'),dict) or str(bonus.get('isCancel',0)) != '0':
                        gaps.append(key)
                        continue
                    normalized = normalize_official(match,bonus['oddsHistory'],datetime.now(timezone.utc).isoformat(),index)
                    if not any(result_record(r) for r in normalized) or not any(quote_records(r) for r in normalized):
                        gaps.append(key)
                    rows.extend(normalized)
                    time.sleep(.25)
                payload = {'matches':rows}
                if gaps or not rows or len(games)!=int(data.get('total',len(games))) or day>=datetime.now(BJ).date():
                    statuses.append(dict(date=str(day),status='partial',unresolved=gaps,received=len(games),
                                         **store.ingest(payload)))
                else:
                    temp = path.with_suffix('.tmp')
                    temp.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
                    temp.replace(path)
                    statuses.append({'date': str(day), 'status': 'ok', **store.import_file(path)})
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            statuses.append({'date': str(day), 'status': 'source_unavailable', 'error_type': type(error).__name__,
                             'http_status': getattr(getattr(error, 'response', None), 'status_code', None),
                             'source_url': BASE, 'checked_at': datetime.now(timezone.utc).isoformat()})
            # Do not hammer an unavailable source or mark the missing day complete.
            break
        day += timedelta(days=1)
    return statuses


def import_archives(store, directory, start=None, end=None):
    root = Path(directory)
    files = sorted({*root.glob('history_*.json'), *root.glob('snapshots/*.json')})
    reports = []
    for path in files:
        text = path.name.removeprefix('history_')[:10]
        if (start and text < start) or (end and text > end):
            continue
        reports.append({'file': path.name, **store.import_file(path)})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', default='data/research/history.sqlite')
    parser.add_argument('--archive')
    parser.add_argument('--input', action='append', default=[])
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--public', action='store_true')
    parser.add_argument('--report')
    args = parser.parse_args()
    if args.public and (not args.start or not args.end):
        parser.error('--public requires --start and --end')
    for value in (args.start, args.end):
        if value:
            date.fromisoformat(value)
    store = ResearchStore(args.db)
    try:
        files = import_archives(store, args.archive, args.start, args.end) if args.archive else []
        files.extend({'file': Path(path).name, **store.import_file(path)} for path in args.input)
        public = fetch_public(store, args.start, args.end, Path(args.db).parent / 'public') if args.public else []
        report = {'coverage': store.coverage(), 'files': files, 'public_source': public}
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'coverage': report['coverage'], 'public_source': public}, ensure_ascii=False))
    finally:
        store.close()
    if any(item['status'] in ('source_unavailable','partial') for item in public):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
