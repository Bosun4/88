"""One verified ESPN pre-match summary. Never synthesize timestamps or merge books."""
from datetime import datetime, timedelta, timezone
import re

import requests

from .espn_results import LEAGUES, verified_teams
from .fixture_identity import kickoff_time, parse_time

SIDES = ('home', 'away')
IDENTITY = ('league', 'home_team', 'away_team', 'kickoff_at', 'espn_ids', 'espn_event_id')


def endpoint(row):
    league = LEAGUES.get(row.get('league'))
    event = str(row.get('espn_event_id') or '')
    if not league or league == 'all' or not re.fullmatch(r'[1-9][0-9]{0,11}', event):
        return None
    return f'https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary?event={event}'


def _price(value):
    # US moneyline odds, not decimal prices or percentages.
    if not isinstance(value, str) or not re.fullmatch(r'[+-][1-9][0-9]{2,5}', value):
        raise ValueError('invalid_american_odds')
    n = int(value)
    return round(1 + (n / 100 if n > 0 else 100 / -n), 4)


def _market(data):
    """Only a complete three-way, spread and total from the same observed book."""
    if not isinstance(data, dict) or data.get('book') != 'DraftKings':
        return None
    try:
        result = {side: _price(data['h2h'][side]) for side in ('home', 'draw', 'away')}
        spread, total = {}, {}
        for kind, keys, readings in (('spreads', SIDES, spread), ('totals', ('over', 'under'), total)):
            points = []
            for side in keys:
                item = data[kind][side]
                line = item['line']
                prefix = side[0] if kind == 'totals' else '[+-]?'
                if not isinstance(line, str) or not re.fullmatch(prefix + r'[0-9]{1,2}(?:\.(?:0|25|5|75))?', line):
                    return None
                points.append(float(line[1:] if kind == 'totals' else line))
                readings[side] = _price(item['odds'])
            a, b = points
            if (a != -b if kind == 'spreads' else a != b or a <= 0):
                return None
            readings['point'] = a
        return dict(book='DraftKings', h2h=result, spreads=spread, totals=total, quoted_at=None,
                    kind='observation', note='十进制赔率；主队让球为负，报价更新时间未知，仅作采集时点对照。')
    except (KeyError, TypeError, ValueError):
        return None


def _extract_market(items, ids):
    books = [q for q in items if isinstance(q, dict) and isinstance(q.get('provider'), dict)
             and (str(q['provider'].get('id')) == '100' or q['provider'].get('name') == 'DraftKings')]
    if len(books) != 1:
        return None
    q, = books
    if str(q['provider'].get('id')) != '100' or q['provider'].get('name') != 'DraftKings':
        return None
    try:
        if any(str(q[s+'TeamOdds']['team']['id']) != ids[s] for s in SIDES):
            return None
        def pair(key, sides):
            return {s: {k: q[key][s]['close'][k] for k in ('line', 'odds')} for s in sides}
        # The API calls its current slot 'close' even before kickoff. It gives no quote time.
        values = dict(book='DraftKings', h2h={s: q['moneyline'][s]['close']['odds'] for s in ('home','draw','away')},
                      spreads=pair('pointSpread', SIDES), totals=pair('total', ('over', 'under')))
        if _market(values):
            return values
    except (KeyError, TypeError):
        return None


def _lineup(teams, ids):
    if not isinstance(teams, dict) or set(teams) != set(SIDES):
        return None
    result, seen = {}, set()
    for side in SIDES:
        team = teams[side]
        if not isinstance(team, dict) or team.get('id') != ids[side]:
            return None
        players, formation = team.get('players'), team.get('formation')
        if not isinstance(players, list) or len(players) != 11:
            return None
        starters = []
        for p in players:
            if not isinstance(p, dict):
                return None
            pid, name = p.get('id'), p.get('name')
            if (not isinstance(pid, str) or not pid.isdecimal() or pid in seen or not isinstance(name, str)
                    or not name.strip() or len(name) > 100 or not name.isprintable()):
                return None
            seen.add(pid)
            starters.append({'id': pid, 'name': name.strip()})
        result[side] = dict(id=ids[side], players=starters,
                            formation=formation if re.fullmatch(r'[1-9](?:-[1-9]){1,5}', str(formation)) else None)
    return result


def _extract_lineup(rosters, ids):
    if not isinstance(rosters, list) or len(rosters) != 2:
        return None
    teams = {}
    try:
        for t in rosters:
            starters = [{'id': str(p['athlete']['id']), 'name': p['athlete']['displayName']}
                        for p in t['roster'] if p.get('starter') is True]
            teams[t['homeAway']] = dict(id=str(t['team']['id']), players=starters, formation=t.get('formation'))
    except (KeyError, TypeError, AttributeError):
        return None
    return _lineup(teams, ids)


def parse_summary(row, body, observed):
    """Reject a changed fixture, a live report, or an incomplete identity before reading odds/XIs."""
    url, event_id, ids = endpoint(row), row['espn_event_id'], row['espn_ids']
    start = kickoff_time(row)
    header = body['header']
    game, = header['competitions']
    status = game['status']['type']
    teams = verified_teams(row, header, game)
    if (not url or not start or observed >= start or str(header['id']) != event_id or str(game['id']) != event_id
            or header['league']['slug'] != LEAGUES[row['league']] or parse_time(game['date']) != start
            or status.get('name') != 'STATUS_SCHEDULED' or status.get('state') != 'pre'
            or status.get('completed') is not False or not teams
            or {s: str(t['team']['id']) for s, t in teams.items()} != ids):
        raise ValueError('unverified_prematch_summary')
    offers = body.get('odds')
    identity = {k: row[k] for k in IDENTITY}
    identity['espn_ids'] = dict(ids)
    return dict(source='espn', source_url=url, captured_at=observed.isoformat(), **identity,
                american=_extract_market(offers, ids) if isinstance(offers, list) else None,
                lineups=_extract_lineup(body.get('rosters'), ids))


def read_summary(row):
    response = requests.get(endpoint(row), timeout=(3, 6), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError('unexpected_summary_status')
    return parse_summary(row, response.json(), datetime.now(timezone.utc))


def confirmed(row, cutoff):
    """Rebuild from whitelisted fields; an observation time is never the bookmaker's clock."""
    packet, start, url = row.get('espn_prematch'), kickoff_time(row), endpoint(row)
    if not url or not start or not isinstance(packet, dict):
        return {}, {}
    observed, ids = parse_time(packet.get('captured_at')), row.get('espn_ids')
    if (not observed or not observed <= cutoff < start or packet.get('source') != 'espn'
            or (packet.get('published_at') and not (parse_time(packet['published_at'])
                                                     and parse_time(packet['published_at']) <= observed))
            or packet.get('source_url') != url or not isinstance(ids, dict) or set(ids) != set(SIDES)
            or not all(isinstance(i, str) and i.isdecimal() for i in ids.values()) or ids['home'] == ids['away']
            or any(not row.get(k) or packet.get(k) != row[k] for k in IDENTITY)):
        return {}, {}
    proof = dict(source='espn', source_url=url, captured_at=observed.isoformat(), event_id=row['espn_event_id'])
    market = _market(packet.get('american')) if cutoff - observed <= timedelta(hours=1) else None
    teams = _lineup(packet.get('lineups'), ids)
    return ({**proof, **market} if market else {}, {**proof, **teams} if teams else {})
