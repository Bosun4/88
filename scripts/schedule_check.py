"""Optional official schedule cross-check. Never manufacture missing prediction rows."""
from collections import defaultdict
from datetime import datetime, timezone
import re
import requests
from scripts.fixture_identity import kickoff_time, parse_time

from scripts.sporttery import URL, complete_schedule


def check(rows, day, fixtures, stamp):
    by_number = defaultdict(list)
    index = defaultdict(list)
    for row in rows:
        by_number[row.get('match_num')].append(row)
    for game in fixtures:
        if game.get('businessDate') == day and game.get('matchNumStr'):
            index[game['matchNumStr']].append(game)
    gaps, conflicts, matched = [], [], 0
    for number, group in index.items():
        g = group[0]
        at = parse_time(f'{g.get("matchDate")}T{g.get("matchTime")}+08:00')
        fields = dict(home_team=g.get('homeTeamAbbName'), away_team=g.get('awayTeamAbbName'), league=g.get('leagueAbbName'))
        if not at or not all(fields.values()) or len(group)!=1:
            conflicts.append(number)
            continue
        if at <= stamp:
            continue
        local = by_number.get(number, [])
        if not local:
            gaps.append(dict(**fields, match_num=number, kickoff_at=at.isoformat()))
            continue
        if len(local)!=1 or kickoff_time(local[0])!=at or any(local[0].get(k)!=v for k,v in fields.items()):
            conflicts.append(number)
            continue
        matched += 1
        ranks = {}
        for side in ('home','away'):
            rank = re.fullmatch(r'\[' + re.escape(fields['league']) + r'([1-9][0-9]?)\]', str(g.get(side+'Rank') or ''))
            if rank:
                ranks[side] = int(rank[1])
        if len(ranks)==2 and ranks['home']!=ranks['away']:
            local[0]['official_rank_note'] = dict(**fields, match_num=number, kickoff_at=at.isoformat(),
                captured_at=stamp.isoformat(), source_url=URL, source='sporttery', positions=ranks)
    return dict(status='checked' if index else 'day_unavailable', source_url=URL, captured_at=stamp.isoformat(),
                matched=matched, missing=gaps, conflicts=conflicts)


def observed_rank(row):
    note = row.get('official_rank_note') or {}
    until, start = parse_time(row.get('analysis_cutoff')), kickoff_time(row)
    captured = parse_time(note.get('captured_at')) if isinstance(note, dict) else None
    if (not captured or not until or not start or not captured <= until < start or note.get('source_url')!=URL
            or parse_time(note.get('kickoff_at'))!=start or note.get('source')!='sporttery'
            or any(not row.get(k) or row[k]!=note.get(k) for k in ('match_num','league','home_team','away_team'))):
        return {}
    ranks = note.get('positions')
    if not isinstance(ranks, dict) or any(type(ranks.get(k)) is not int or not 1<=ranks[k]<=99 for k in ('home','away')):
        return {}
    return {'home':ranks['home'], 'away':ranks['away'], 'source':'sporttery', 'source_url':URL, 'captured_at':note['captured_at']}


def cross_check(rows, day, *, supplement=False):
    try:
        response = requests.get(URL, headers={'Referer':'https://www.sporttery.cn/','User-Agent':'Mozilla/5.0'},timeout=6)
        response.raise_for_status()
        body = response.json()
        if body.get('success') is not True:
            return {'status':'source_rejected'}
        entries = [g for group in body['value']['matchInfoList'] for g in group['subMatchList']]
        now = datetime.now(timezone.utc)
        report = check(rows, day, entries, now)
        return complete_schedule(rows, day, entries, now, report) if supplement else report
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {'status':'unavailable','reason':type(exc).__name__}
