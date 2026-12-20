"""Check bookmaker lines by event, timestamp, source and paired outcomes."""
from collections import Counter
from math import isfinite
from scripts.fixture_identity import parse_time, kickoff_time
from scripts.research_data import odds, valid_url


ALIASES = {
    '国际米兰': ('Inter', 'Inter Milan', 'Internazionale'), 'AC米兰': ('AC Milan', 'Milan'),
    '巴黎圣曼': ('Paris Saint Germain', 'Paris Saint-Germain', 'Paris Saint Germain FC', 'PSG'),
    '摩纳哥': ('AS Monaco', 'Monaco'), '红色小鬼': ('Lincoln Red Imps', 'Lincoln Red Imps FC'),
    '拉齐奥': ('Lazio', 'SS Lazio'), '西班牙人': ('Espanyol', 'RCD Espanyol'),
    '鹿岛鹿角': ('Kashima Antlers',), '鹿岛': ('Kashima Antlers',),
    '贝红星': ('Red Star Belgrade', 'FK Crvena Zvezda'), '特拉布宗': ('Trabzonspor',),
    '特温特': ('Twente', 'FC Twente'), '阿拉木图': ('Kairat Almaty', 'Kairat'),
    '北西兰': ('FC Nordsjælland', 'Nordsjaelland'), '库奥皮奥': ('KuPS', 'KuPS Kuopio'),
    '中日德兰': ('FC Midtjylland', 'Midtjylland'), '斯海杜克': ('Hajduk Split', 'HNK Hajduk Split'),
    '亚特兰大': ('Atalanta', 'Atalanta BC'), '米亚尔比': ('Mjällby AIF', 'Mjallby AIF'),
    '根特': ('Gent', 'KAA Gent'), '布兰': ('Brann', 'SK Brann'),
    '阿贾克斯': ('Ajax', 'Ajax Amsterdam'), '赫塔费': ('Getafe', 'Getafe CF')}


# Extra feed labels are deliberately separate from the settlement dictionary.
CLUB_ALIASES = {
    '曼联': ('Manchester United', 'Man Utd'), '拜仁': ('Bayern Munich', 'Bayern München', 'FC Bayern München'),
    '莱红牛': ('RB Leipzig',), '诺丁汉': ('Nottingham Forest',), '桑德兰': ('Sunderland',),
    '阿德莱德': ('Adelaide United',), '纽喷气机': ('Newcastle Jets',),
    '奈梅亨': ('NEC Nijmegen', 'NEC'), '海牙': ('ADO Den Haag',),
    '佛罗伦萨': ('Fiorentina', 'ACF Fiorentina'), '博洛尼亚': ('Bologna', 'Bologna FC 1909'),
    '巴列卡诺': ('Rayo Vallecano',), '马拉加': ('Málaga', 'Málaga CF'), '南锡': ('Nancy', 'AS Nancy Lorraine'),
    '威尼斯': ('Venezia', 'Venezia FC'), '蒙扎': ('Monza', 'AC Monza'), '都灵': ('Torino', 'Torino FC'),
    '卡利亚里': ('Cagliari', 'Cagliari Calcio'), '弗赖堡': ('SC Freiburg', 'Freiburg'),
    '斯图加特': ('VfB Stuttgart', 'Stuttgart'), '塞尔塔': ('Celta Vigo', 'Celta de Vigo', 'Celta'),
    '柏林联合': ('Union Berlin', '1. FC Union Berlin'), '霍芬海姆': ('1899 Hoffenheim', 'TSG Hoffenheim', 'Hoffenheim'),
    '沙尔克04': ('Schalke 04', 'FC Schalke 04'), '门兴': ('Borussia Mönchengladbach', 'Borussia Monchengladbach'),
}


def same_name(name, actual, default):
    return bool(name and actual and str(actual).strip().casefold() in
                {str(s).strip().casefold() for s in (default, *ALIASES.get(name, ()), *CLUB_ALIASES.get(name, ())) if s})


def paired(event, now):
    rows = []
    for book in event.get('bookmakers') or []:
        if not isinstance(book, dict) or not isinstance(book.get('key'), str) or not book['key']:
            continue
        for m in book.get('markets') or []:
            if not isinstance(m, dict) or m.get('key') not in ('spreads', 'totals'):
                continue
            stamp = parse_time(m.get('last_update') or book.get('last_update'))
            if not stamp or not 0 <= (now-stamp).total_seconds() <= 3600:
                continue
            spread = m['key'] == 'spreads'
            names = (event['home_team'], event['away_team']) if spread else ('Over','Under')
            raw = m.get('outcomes') or []
            if len(raw) != 2 or not all(isinstance(o,dict) and isinstance(o.get('name'),str) for o in raw):
                continue
            sides = {o['name']:o for o in raw}
            if len(sides)!=2 or set(sides) != set(names):
                continue
            a,b = [sides[k].get('point') for k in names]
            prices = [odds(sides[k].get('price')) for k in names]
            if (not all(prices) or not all(type(x) in (float,int) and isfinite(x) for x in (a,b))
                    or (a != -b if spread else a != b or a <= 0)):
                continue
            rows.append({'bookmaker':book['key'], 'market':m['key'], 'point':a,
                         'prices':dict(zip(('home','away') if spread else ('over','under'),prices)),
                         'last_update':stamp.isoformat()})
    counts = Counter((r['bookmaker'],r['market']) for r in rows)
    return [r for r in rows if counts[(r['bookmaker'],r['market'])] == 1]


def confirmed(row, cutoff):
    evidence = row.get('international_lines') or {}
    if not isinstance(evidence,dict):
        return {}
    capture, start = parse_time(evidence.get('captured_at')), kickoff_time(row)
    if (not start or not capture or not capture <= cutoff < start or not evidence.get('event_id')
            or not valid_url(evidence.get('source_url')) or evidence.get('source') != 'the_odds_api'
            or parse_time(evidence.get('kickoff_at')) != start or
            any(not row.get(k) or row[k] != evidence.get(k) for k in ('league','home_team','away_team'))):
        return {}
    items = [x for x in evidence.get('quotes', []) if isinstance(x,dict)
             and (at := parse_time(x.get('last_update'))) and at <= capture
             and 0 <= (cutoff-at).total_seconds() <= 3600]
    if not items:
        return {}
    result = {**evidence,'quotes':items}
    result.pop('mean_1x2', None)
    books = [x for x in items if x.get('market') == 'h2h' and all(odds((x.get('prices') or {}).get(k)) for k in ('home','draw','away'))]
    if books:
        result['mean_1x2'] = {k:round(sum(odds(x['prices'][k]) for x in books)/len(books),3) for k in ('home','draw','away')}
    return result
