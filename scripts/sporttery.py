"""Sporttery five-market observations. One packet per fixture; never splice market cells."""
from collections import Counter
from datetime import date, timedelta
import re

from scripts.fixture_identity import kickoff_time, parse_time
from scripts.research_data import MARKETS, SCORES, handicap_value, odds, markets

URL = 'https://webapi.sporttery.cn/gateway/uniform/football/getMatchCalculatorV1.qry?channel=c&poolCode=hhad,had,ttg,crs,hafu'
MARKET_CODES = {'result':'had','handicap':'hhad','correct_score':'crs','total_goals':'ttg','half_full_time':'hafu'}


def decode(market, packet):
    if market in ('result', 'handicap'):
        fields = dict(zip(MARKETS[market], ('h','d','a')))
    elif market == 'correct_score':
        fields = {score: f's0{score[0]}s0{score[2]}' for score in SCORES}
        fields.update({'胜其他':'s1sh','平其他':'s1sd','负其他':'s1sa'})
    elif market == 'total_goals':
        fields = {k: f's{i}' for i,k in enumerate(MARKETS[market])}
    else:
        fields = {k: k.translate(str.maketrans('spf','hda')) for k in MARKETS[market]}
    result = {}
    for label, field in fields.items():
        value = packet.get(field)
        if market == 'correct_score' and value is None:
            legacy = SCORES.get(label)
            alt = (dict(w='h', s='d', l='a')[legacy[0]] + legacy[1:] if legacy else
                   {'胜其他':'hOther','平其他':'dOther','负其他':'aOther'}[label])
            value = packet.get(field.replace('s1s','s-1s') if not legacy else alt, packet.get(alt))
        if odds(value) is not None:
            result[label] = odds(value)
    return result


def observation(game, day, now):
    number = game.get('matchNumStr')
    identity = str(game.get('matchId') or '')
    start = parse_time(f"{game.get('matchDate')}T{game.get('matchTime')}+08:00")
    sides = [game.get(k) for k in ('homeTeamAbbName','awayTeamAbbName','leagueAbbName')]
    business = date.fromisoformat(day)
    if (game.get('businessDate') != day or game.get('matchStatus') != 'Selling'
            or str(game.get('sellStatus')) not in ('1', '2') or not identity.isdecimal() or int(identity) < 1
            or not start or start <= now or not isinstance(number,str)
            or not re.fullmatch('周'+'一二三四五六日'[business.weekday()]+r'[0-9]{3}',number)
            or game['matchDate'] not in (day, (business+timedelta(days=1)).isoformat())
            or not all(isinstance(x,str) and x.strip() for x in sides) or sides[0] == sides[1]):
        return None
    prices, clocks = {}, {}
    for name, code in MARKET_CODES.items():
        data = game.get(code) or {}
        if not isinstance(data,dict):
            return None
        values = decode(name,data)
        if name == 'result' and not values:
            continue
        stamp = parse_time(f"{data.get('updateDate')}T{data.get('updateTime')}+08:00")
        if not stamp or stamp > now or set(values) != set(MARKETS[name]):
            return None
        prices[name], clocks[name] = values, stamp.isoformat()
    # Selling fixtures can carry sellStatus=1. Require a unique, explicitly
    # selling pool for every quoted market; older status=2 packets may omit poolList.
    if 'poolList' in game or str(game['sellStatus']) == '1':
        pools = game.get('poolList')
        if not isinstance(pools, list) or not all(isinstance(p, dict) for p in pools):
            return None
        known = {code.upper() for code in MARKET_CODES.values()}
        wanted = {MARKET_CODES[k].upper() for k in prices}
        offered = [p for p in pools if str(p.get('poolCode')) in known]
        if (len(offered) != len(wanted) or {p['poolCode'] for p in offered} != wanted
                or any(p.get('poolStatus') != 'Selling' for p in offered)):
            return None
    line = handicap_value(game['hhad'].get('goalLine'))
    if line is None or ('goalLineValue' in game['hhad'] and handicap_value(game['hhad']['goalLineValue']) != line):
        return None
    flat = {MARKETS[name][k]:v for name,group in prices.items() for k,v in group.items()}
    return dict(source='sporttery', source_url=URL, source_event_id=identity, match_id='sporttery:'+identity,
                date=day, match_num=number, league=sides[2], home_team=sides[0], away_team=sides[1],
                kickoff_at=start.isoformat(), kickoff_status='known', stime=int(start.timestamp()),
                captured_at=now.isoformat(), market_timestamps=clocks, give_ball=line,
                market_type='open' if 'result' in prices else 'handicap_only',
                sp_home=flat.pop('sp_home',None), sp_draw=flat.pop('sp_draw',None), sp_away=flat.pop('sp_away',None),
                v2_odds_dict=flat, collection_diagnostics=[{'source':'sporttery','status':'official_supplement'}])


def signature(row):
    return (kickoff_time(row),row.get('league'),row.get('home_team'),row.get('away_team'))


def complete_schedule(rows, day, fixtures, now, report):
    """Keep a matching primary intact. Supplement only unambiguous pre-kickoff gaps."""
    missing = {g['match_num'] for g in report['missing']}
    conflicts = set(report['conflicts'])
    packets = [g for g in fixtures if g.get('businessDate')==day]
    ids = Counter(str(g.get('matchId')) for g in packets)
    counts = Counter(g.get('matchNumStr') for g in packets)
    by_key = {signature(r):r for r in rows}
    names = {r.get('match_num'):r for r in rows}
    expanded, invalid = [], []
    valid = []
    for g in packets:
        num = g.get('matchNumStr')
        if num in conflicts or not num or counts[num]!=1:
            continue
        item = observation(g,day,now)
        if not item or ids[str(g.get('matchId'))]!=1:
            if num in missing or num in names:
                invalid.append(num)
            continue
        valid.append(item)
    unique = Counter(signature(item) for item in valid)
    for item in valid:
        num = item['match_num']
        key = signature(item)
        local = names.get(num)
        if unique[key]!=1 or (local and signature(local)!=key) or (not local and key in by_key):
            conflicts.add(num)
            continue
        if local:
            baseline, official = markets(local), markets(item)
            delta = {m:sum(baseline[m].get(k)!=v for k,v in quotes.items()) for m,quotes in official.items()}
            local['official_comparison'] = {k:item[k] for k in ('source','source_url','match_id','league','home_team',
                'away_team','kickoff_at','match_num','captured_at','market_timestamps','give_ball')}
            local['official_comparison'].update(differences=delta, prices=official,
                line_changed=handicap_value(local.get('give_ball'))!=item['give_ball'])
        elif num in missing:
            rows.append(item)
            expanded.append(num)
    if expanded:
        rows.sort(key=lambda r:str(r.get('match_num') or ''))
    report.update(added=expanded, rejected=invalid, conflicts=sorted(conflicts),
                  unresolved=[x for x in report['missing'] if x['match_num'] not in expanded], final_count=len(rows))
    return report


def verified_comparison(row,cutoff):
    p = row.get('official_comparison')
    if not isinstance(p,dict) or p.get('source')!='sporttery' or p.get('source_url')!=URL:
        return {}
    captured = parse_time(p.get('captured_at'))
    start = kickoff_time(row)
    times = p.get('market_timestamps') or {}
    if (not start or not captured or not captured <= cutoff < start or signature(p)!=signature(row)
            or p.get('match_num')!=row.get('match_num') or not re.fullmatch('sporttery:[0-9]+',str(p.get('match_id')))
            or not isinstance(times,dict) or not isinstance(p.get('prices'),dict) or set(times)!=set(p.get('prices') or {}) or not times
            or any(not parse_time(t) or parse_time(t)>captured for t in times.values())):
        return {}
    groups = p.get('prices')
    if (not isinstance(groups,dict) or set(groups) not in (set(MARKETS),set(MARKETS)-{'result'})
            or handicap_value(p.get('give_ball')) is None or any(
                not isinstance(g,dict) or set(g)!=set(MARKETS[m]) or not all(odds(x) for x in g.values())
                for m,g in groups.items())):
        return {}
    baseline = markets(row)
    return {**p, 'line_changed':handicap_value(row.get('give_ball'))!=handicap_value(p['give_ball']),
            'differences':{m:sum(baseline[m].get(k)!=odds(v) for k,v in g.items()) for m,g in groups.items()}}
