"""Standings bound to the scheduled fixture by competition, season and team IDs."""
from datetime import datetime, timezone
import requests
from scripts.fixture_identity import kickoff_time, parse_time
from scripts.espn_results import LEAGUES


def endpoint(league):
    code = LEAGUES.get(league, '')
    return 'https://site.api.espn.com/apis/v2/sports/soccer/'+code+'/standings' if code.endswith(('.1','.2')) else None


def load_table(league):
    response = requests.get(endpoint(league), timeout=7)
    response.raise_for_status()
    return response.json(), datetime.now(timezone.utc).isoformat()


def bind(row, ids, packet):
    body, stamp = packet
    season = body.get('season') or {}
    start, end = (parse_time(season.get(k)) for k in ('startDate','endDate'))
    kickoff, captured = kickoff_time(row), parse_time(stamp)
    url = endpoint(row['league'])
    if (not url or not start or not end or not kickoff or not captured or not captured < kickoff
            or not start <= kickoff < end or not season.get('year')
            or (row.get('season') and str(row['season'])!=str(season['year']))
            or set(ids) != {'home','away'} or len(set(ids.values()))!=2):
        return None
    matches = []
    for group in body.get('children',[]):
        teams = {}
        for entry in (group.get('standings') or {}).get('entries',[]):
            ident = str((entry.get('team') or {}).get('id'))
            if ident not in ids.values():
                continue
            if ident in teams:
                return None
            stats = {st['name']:st.get('value') for st in entry.get('stats',[]) if isinstance(st,dict) and st.get('name')}
            keys = {'rank':'rank','points':'points','played':'gamesPlayed','gf':'pointsFor','ga':'pointsAgainst'}
            values = {key:stats.get(name) for key,name in keys.items()}
            if any(type(n) not in (int,float) or not float(n).is_integer() or abs(n)>999 for n in values.values()):
                return None
            if values['rank']<1 or values['played']<1 or min(values['gf'],values['ga'])<0:
                return None
            teams[ident] = {k:int(v) for k,v in values.items()}
        if len(teams)==2:
            matches.append({k:teams[i] for k,i in ids.items()})
    if len(matches)!=1 or matches[0]['home']['rank']==matches[0]['away']['rank']:
        return None
    return dict(source='espn',source_url=url, captured_at=stamp, season=season['year'], start=season['startDate'],
                end=season['endDate'], league=row['league'], kickoff_at=row['kickoff_at'], home_team=row['home_team'],
                away_team=row['away_team'], espn_ids=dict(ids),table=matches[0])


def confirmed_table(row):
    note = row.get('espn_standings')
    if not isinstance(note,dict) or note.get('source')!='espn' or not endpoint(row.get('league')):
        return {}
    stamp, start, end = (parse_time(note.get(k)) for k in ('captured_at','start','end'))
    cutoff, kickoff = parse_time(row.get('analysis_cutoff')), kickoff_time(row)
    if (not stamp or not start or not end or not cutoff or not kickoff or not stamp <= cutoff < kickoff
            or not start <= kickoff < end or kickoff_time(note)!=kickoff or note.get('source_url')!=endpoint(row['league'])
            or not note.get('espn_ids') or note.get('espn_ids')!=row.get('espn_ids')
            or any(not row.get(k) or row.get(k)!=note.get(k) for k in ('league','home_team','away_team'))
            or (row.get('season') and str(row['season'])!=str(note.get('season')))):
        return {}
    ids, table = note.get('espn_ids'), note.get('table')
    if (not isinstance(ids,dict) or set(ids) != {'home','away'} or not note.get('season')
            or not all(isinstance(x,str) and x.isdecimal() for x in ids.values())
            or ids['home']==ids['away'] or not isinstance(table,dict)):
        return {}
    for side in ids:
        entry = table.get(side)
        if (not isinstance(entry,dict) or set(entry) != {'rank','played','points','gf','ga'}
                or any(type(n) is not int or abs(n)>999 for n in entry.values())
                or min(entry['rank'],entry['played'])<1 or min(entry['gf'],entry['ga'])<0
                or entry['points'] > 3*entry['played']):
            return {}
    return note if table['home']['rank'] != table['away']['rank'] else {}
