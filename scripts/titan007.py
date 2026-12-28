"""Read Titan's public schedule, completed fixtures and bookmaker 1X2 observations."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from html import unescape
import math
import os
import re
import shutil
import subprocess

import requests

from .fixture_identity import kickoff_time, parse_time

BEIJING = timezone(timedelta(hours=8))
LEAGUES = {'欧冠': '欧冠杯', '欧罗巴': '欧罗巴杯', '欧协联': '欧协联', '世界杯': '世界杯',
           '法甲': '法甲', '英超': '英超', '德甲': '德甲', '意甲': '意甲', '西甲': '西甲',
           '荷甲': '荷甲', '葡超': '葡超', '英冠': '英冠', '芬超': '芬超', '法乙': '法乙', '德乙': '德乙',
           '日职': '日职联', '澳超': '澳超'}
TEAMS = {'国际图尔': '图尔库国际', '坦山猫': '埃尔维斯', 'TPS图尔': 'TPS土尔库',
         '库奥皮奥': '古比斯', '赫尔火花': '格尼斯坦', 'AC奥卢': '奥卢',
         '塞伊奈': '塞伊奈约基', '瓦萨': 'VPS瓦萨',
         '比亚韦': '比亚韦斯托克雅盖隆', '阿尔克马': '阿尔克马尔', '格风暴': '格拉茨风暴',
         '安德莱': '安德莱赫特', '帕纳辛纳': '帕纳辛纳科斯', '贝西克塔': '贝西克塔斯',
         '圣吉联合': '圣吉罗斯', '比尔森': '比尔森胜利', '圣特赖登': '圣图尔登',
         '阿尔及利': '阿尔及利亚', '乌兹别克': '乌兹别克斯坦',
         '沙特': '沙特阿拉伯', '刚果金': '刚果民主共和国', '弗洛西诺': '弗洛西诺尼', '雷克斯': '雷克瑟姆'}
# Short lottery labels are competition-specific. Do not relax kickoff or side matching.
LOCAL_NAMES = {
    '澳超': {'麦克阿瑟': '麦克阿瑟FC', '中央海岸': '中央海岸水手', '布里斯班': '布里斯班狮吼',
           '墨胜利': '墨尔本胜利', '纽喷气机': '纽卡斯尔喷气机', '西悉尼': '西悉尼流浪者'},
    '日职': {'神户胜利': '神户胜利船'},
    '葡超': {'葡国民': '葡萄牙国民', '里斯本': '葡萄牙体育'},
    '英超': {'曼联': '曼彻斯特联', '诺丁汉': '诺丁汉森林', '曼城': '曼彻斯特城', '维拉': '阿斯顿维拉',
           '纽卡斯尔': '纽卡斯尔联', '伊普斯': '伊普斯维奇', '布伦特': '布伦特福德', '热刺': '托特纳姆热刺'},
    '英冠': {'谢菲联': '谢菲尔德联', '米堡': '米德尔斯堡', '加的夫城': '卡迪夫城',
           '西布罗姆': '西布罗姆维奇', '伍尔弗': '狼队'},
    '德甲': {'埃沃斯堡': '埃尔沃斯贝格', '门兴': '门兴格拉德巴赫'},
    '法甲': {'巴黎圣曼': '巴黎圣日耳曼'},
}
BOOKMAKERS = {'281': 'Bet 365', '80': 'Macauslot', '115': 'William Hill', '177': 'Pinnacle'}
ROWS = re.compile(r"<tr\b[^>]*?\bsId=['\"](\d+)['\"][^>]*>(.*?)</tr>", re.I | re.S)
CELLS = re.compile(r'<td\b[^>]*>(.*?)</td>', re.I | re.S)


def page_url(day, completed=False):
    return f'https://bf.titan007.com/football/{"Over" if completed else "Next"}_{day:%Y%m%d}.htm'


def _text(cell):
    return unescape(re.sub(r'<[^>]+>', '', cell)).strip()


def _team(cell):
    return re.sub(r'\[[^\]]*\]|\(中\)|（中）', '', _text(cell)).strip()


def parse_page(html, day, completed=False):
    """Page covers parts of two Beijing calendar days. Validate the page's own date."""
    title = re.search(r'<title>([^<]+)</title>', html, re.I)
    if not title or f'{day:%Y年%m月%d日}' not in title[1]:
        raise ValueError('unexpected_schedule_date')
    found = []
    for sid, row in ROWS.findall(html):
        cols = CELLS.findall(row)
        if len(cols) < 7:
            continue
        stamp = _text(cols[1])
        days = [day, day + timedelta(days=1)]
        pattern = r'(\d{1,2})日(\d{2}:\d{2})' if completed else r'(\d{1,2}-\d{1,2}) (\d{2}:\d{2})'
        m = re.fullmatch(pattern, stamp)
        if not m:
            continue
        parts = tuple(map(int, m[1].split('-')))
        d = next((v for v in days if ((v.day,) if completed else (v.month, v.day)) == parts), None)
        if not d:
            continue
        try:
            kickoff = datetime.fromisoformat(d.isoformat() + 'T' + m[2]).replace(tzinfo=BEIJING)
        except ValueError:
            continue
        comp = re.search(r'<span[^>]*>([^<]+)</span>', cols[0])
        if not comp:
            continue
        event = {'id': sid, 'kickoff_at': kickoff.astimezone(timezone.utc).isoformat(),
                 'league': _text(comp[1]), 'home': _team(cols[3]), 'away': _team(cols[5]),
                 'source_url': page_url(day, completed)}
        if completed:
            if _text(cols[2]) != '完' or not re.fullmatch(r'\d+-\d+', _text(cols[4])):
                continue
            event['actual_score'] = _text(cols[4])
        found.append(event)
    if not found:
        raise ValueError('no_fixture_rows')
    return found


def read_public(url, encoding):
    # On Windows the published fixture pages negotiate TLS with the system client.
    # Read the HTTP status even on errors, without accepting redirects or disabling TLS.
    if os.name == 'nt' and url.startswith('https://bf.titan007.com/football/') and shutil.which('curl.exe'):
        try:
            res = subprocess.run(['curl.exe', '--disable', '--silent', '--proto', '=https', '--connect-timeout', '4',
                                  '--max-time', '12', '--max-filesize', '4000000', '--write-out', '\n%{http_code}',
                                  url], capture_output=True, timeout=14)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError('schedule_transport_unavailable') from exc
        body, _, status = res.stdout.rpartition(b'\n')
        if status.isdigit() and int(status) >= 300:
            raise ValueError(f'http_{int(status)}')
        if res.returncode or status != b'200':
            raise ValueError('schedule_transport_unavailable')
        return body.decode(encoding)
    with requests.get(url, timeout=(4, 7), stream=True, allow_redirects=False) as res:
        res.raise_for_status()
        if res.status_code != 200:
            raise ValueError('unexpected_http_status')
        data = bytearray()
        for chunk in res.iter_content(65536):
            data.extend(chunk)
            if len(data) > 4_000_000:
                raise ValueError('oversized_response')
    return data.decode(encoding)


def _three_prices(values):
    try:
        prices = [float(v) for v in values]
    except ValueError:
        return None
    if len(prices) == 3 and all(math.isfinite(v) and v > 1 for v in prices):
        return dict(zip(('home', 'draw', 'away'), prices))
    return None


def _history(detail, before):
    """Compare distinct source minutes; skip minutes with conflicting prices."""
    minutes = {}
    for record in detail.split(';'):
        cols = record.split('|')
        if len(cols) != 8 or not re.fullmatch(r'\d{4}', cols[7]):
            continue
        try:
            stamp = datetime.strptime(cols[7] + '-' + cols[3], '%Y-%m-%d %H:%M').replace(tzinfo=BEIJING)
        except ValueError:
            continue
        prices = _three_prices(cols[:3])
        if prices and stamp < before:
            if stamp not in minutes:
                minutes[stamp] = prices
            elif minutes[stamp] != prices:
                minutes[stamp] = None
    stamps = sorted(t for t, prices in minutes.items() if prices)
    return [{'quoted_at': t.isoformat(), **minutes[t]} for t in dict.fromkeys(stamps[:1] + stamps[-1:])]


def parse_odds(script, event, before):
    def variable(key):
        match = re.search(r'^var ' + key + r'="([^"]*)";', script, re.M)
        return match[1] if match else ''
    sid = re.search(r'^var ScheduleID=(\d+);', script, re.M)
    time_parts = re.fullmatch(r'(\d{4}),(\d{1,2})-1,(\d{1,2}),(\d{1,2}),(\d{1,2}),(\d{1,2})', variable('MatchTime'))
    if (not sid or sid[1] != event['id'] or variable('hometeam_cn') != event['home']
            or variable('guestteam_cn') != event['away'] or variable('matchname_cn') != event['league']
            or not time_parts or datetime(*map(int, time_parts.groups()), tzinfo=timezone.utc) != parse_time(event['kickoff_at'])):
        raise ValueError('odds_fixture_mismatch')
    game = re.search(r'^var game=Array\(([^\r\n]*)\);', script, re.M)
    if not game:
        raise ValueError('missing_1x2')
    detail = re.search(r'^var gameDetail=Array\(([^\r\n]*)\);', script, re.M)
    histories = dict(re.findall(r'"(\d+)\^([^"]*)"', detail[1])) if detail else {}
    records = {}
    for item in re.findall(r'"([^"]+)"', game[1]):
        fields = item.split('|')
        if len(fields) < 20 or fields[0] not in BOOKMAKERS or fields[2] != BOOKMAKERS[fields[0]]:
            continue
        current = _three_prices(fields[10:13])
        if current:
            records[fields[0]] = {'bookmaker': fields[2], **current,
                                  'history': _history(histories.get(fields[1], ''), before)}
    if not records:
        raise ValueError('missing_complete_1x2')
    return list(records.values())


def _error(exc):
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f'http_{exc.response.status_code}'
    return str(exc) if type(exc) is ValueError else type(exc).__name__


def _load_pages(matches, completed, read):
    days = set()
    for row in matches:
        d = kickoff_time(row).astimezone(BEIJING).date()
        days.update((d - timedelta(days=1), d))
    def schedule(day):
        try:
            return parse_page(read(page_url(day, completed), 'gb18030'), day, completed), None
        except (ValueError, requests.RequestException) as exc:
            return [], _error(exc)
    ordered = sorted(days)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(zip(ordered, pool.map(schedule, ordered)))


def _candidates(row, pages):
    kickoff = kickoff_time(row)
    local = kickoff.astimezone(BEIJING).date()
    aliases = LOCAL_NAMES.get(row['league'], {})
    names = [aliases.get(name, TEAMS.get(name, name)) for name in (row.get('home_team'), row.get('away_team'))]
    return {(e['id'], e.get('actual_score')): e for day in (local-timedelta(days=1), local)
            for e in pages[day][0] if e['league'] == LEAGUES[row['league']]
            and [e['home'], e['away']] == names and parse_time(e['kickoff_at']) == kickoff}


def completed_results(rows, *, read=read_public):
    rows = [r for r in rows if r.get('league') in LEAGUES and kickoff_time(r)]
    pages = _load_pages(rows, True, read)
    errors = [{'day': d.isoformat(), 'source': 'titan007', 'error': error}
              for d, (_, error) in pages.items() if error]
    results = []
    for row in rows:
        candidates = _candidates(row, pages)
        if len(candidates) == 1:
            event = next(iter(candidates.values()))
            results.append({**{k:row[k] for k in ('league','home_team','away_team','home_id','away_id') if k in row},
                            'kickoff_at':event['kickoff_at'], 'actual_score':event['actual_score'],
                            'period':'90min', 'source':'titan007', 'source_url':event['source_url'],
                            'published_at':datetime.now(timezone.utc).isoformat(), 'titan_id':event['id']})
    return results, errors


def attach_titan(matches, *, now=None, read=read_public):
    """Supplement the published evidence, keeping official quotes and source IDs separate."""
    clock = now or (lambda: datetime.now(timezone.utc))
    active = []
    for row in matches:
        row.pop('titan_1x2', None)
        kickoff = kickoff_time(row)
        if row.get('league') not in LEAGUES:
            row.setdefault('collection_diagnostics', []).append({'source':'titan007', 'status':'unsupported_league'})
        elif not kickoff:
            row.setdefault('collection_diagnostics', []).append({'source':'titan007', 'status':'missing_kickoff'})
        elif kickoff > clock():
            active.append(row)
    if not active:
        return
    pages = _load_pages(active, False, read)

    def enrich(row):
        kickoff = kickoff_time(row)
        local = kickoff.astimezone(BEIJING).date()
        relevant = [pages[local-timedelta(days=1)], pages[local]]
        candidates = _candidates(row, pages)
        diagnostic = {'source': 'titan007'}
        row.setdefault('collection_diagnostics', []).append(diagnostic)
        if len(candidates) != 1:
            diagnostic['status'] = 'ambiguous_fixture' if candidates else 'fixture_unmatched'
            if errors := sorted({error for _,error in relevant if error}):
                diagnostic['schedule_errors'] = errors
            return
        event = next(iter(candidates.values()))
        url = f"https://txt.titan007.com/1x2/{event['id']}.js"
        try:
            script = read(url, 'utf-8-sig')
            observed = clock()
            prices = parse_odds(script, event, min(observed, kickoff))
        except (ValueError, requests.RequestException) as exc:
            diagnostic.update(status='odds_unavailable', reason=_error(exc))
            return
        if observed >= kickoff:
            diagnostic['status'] = 'kickoff_passed'
            return
        row['titan_1x2'] = {'source': 'titan007', 'source_url': url, 'schedule_url': event['source_url'],
                            'fixture_id': event['id'], 'captured_at': observed.isoformat(),
                            'home_team': row['home_team'], 'away_team': row['away_team'], 'league': row['league'],
                            'kickoff_at': event['kickoff_at'], 'quotes': prices, 'kind': 'observation'}
        diagnostic.update(status='ok', bookmakers=len(prices))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(enrich, active))
