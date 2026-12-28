"""Bind ESPN full-time results to a scheduled fixture using league, kickoff and both team names."""
from datetime import date, timedelta

import requests

from .fixture_identity import kickoff_time, parse_time
from .team_names import TEAM_NAME_MAPPING

LEAGUES = {"欧冠":"uefa.champions", "英超":"eng.1", "英冠":"eng.2", "意甲":"ita.1", "西甲":"esp.1", "荷甲":"ned.1",
           "德甲":"ger.1", "法甲":"fra.1", "法乙":"fra.2", "葡超":"por.1", "巴甲":"bra.1", "巴西杯":"bra.copa_do_brazil"}
ALIASES = {**TEAM_NAME_MAPPING, "赫尔城":"Hull City", "海伦芬":"Heerenveen","坎布尔":"SC Cambuur","热那亚":"Genoa",
           "都灵":"Torino","普雷斯顿":"Preston North End","奥萨苏纳":"Osasuna","埃尔切":"Elche",
           "前进之鹰":"Go Ahead Eagles","特温特":"FC Twente","纽卡斯尔":"Newcastle United",
           "桑德兰":"Sunderland","拉齐奥":"Lazio","特鲁瓦":"Troyes","沙尔克04":"Schalke 04",
           "阿马多拉":"Estrela","吉维森特":"Gil Vicente","热刺":"Tottenham Hotspur",
           "埃沃斯堡":"SV Elversberg","斯图加特":"VfB Stuttgart","乌迪内斯":"Udinese",
           "格雷米奥":"Grêmio","帕梅拉斯":"Palmeiras","帕尔马":"Parma","尼斯":"Nice",
           "马竞":"Atlético Madrid","贝蒂斯":"Real Betis",
           "罗德兹":"Rodez Aveyron", "兰斯":"Stade de Reims", "阿尔维卡":"Alverca", "摩雷伦斯":"Moreirense",
           "萨巴赫":"Sabah FK", "维京":"Viking FK", "费耶诺德":"Feyenoord Rotterdam",
           "女王巡游":"Queens Park Rangers", "伍尔弗":"Wolverhampton Wanderers", "里斯本":"Sporting CP",
           "斯拉维亚":"Slavia Prague", "布鲁日":"Club Brugge", "巴黎圣曼":"Paris Saint-Germain",
           "雅典AEK":"AEK Athens", "加拉塔萨":"Galatasaray",
           "罗马":"AS Roma", "国际米兰":"Internazionale", "塞尔塔":"Celta Vigo", "桑坦德":"Racing Santander",
           "威尼斯":"Venezia", "佛罗伦萨":"Fiorentina", "赫塔费":"Getafe", "马拉加":"Málaga",
           "弗洛西诺":"Frosinone", "科莫":"Como", "勒沃库森":"Bayer Leverkusen", "莱红牛":"RB Leipzig",
           "比利亚雷":"Villarreal", "莱万特":"Levante", "拉科":"Deportivo", "帕德博恩":"SC Paderborn 07",
           "霍芬海姆":"TSG Hoffenheim", "莱切":"Lecce", "巴伦西亚":"Valencia", "不来梅":"Werder Bremen",
           "西班牙人":"Espanyol", "阿拉维斯":"Alavés", "法兰克福":"Eintracht Frankfurt", "毕尔巴鄂":"Athletic Club",
           "伯恩茅斯":"AFC Bournemouth", "卡利亚里":"Cagliari", "蒙扎":"Monza", "美因茨":"Mainz", "奥格斯堡":"FC Augsburg",
           "科隆":"FC Cologne", "柏林联合":"1. FC Union Berlin", "汉堡":"Hamburg SV", "弗赖堡":"SC Freiburg"}


LEAGUES.update({
    "美职": "usa.1", "英联赛杯": "eng.league_cup", "意大利杯": "ita.coppa_italia", "荷兰杯": "ned.cup",
    "法国杯": "fra.coupe_de_france", "日职": "jpn.1", "澳超": "aus.1", "杯赛": "all", "欧协联": "uefa.europa.conf",
})
ALIASES.update({
    "摩纳哥": "AS Monaco", "鹿岛": "Kashima Antlers",
    "伯明翰": "Birmingham City", "西汉姆联": "West Ham United", "诺丁汉": "Nottingham Forest",
    "里昂": "Lyon", "南锡": "AS Nancy Lorraine",
    "水户蜀葵": "Mito Hollyhock", "东京FC": "FC Tokyo", "长崎航海": "V-Varen Nagasaki",
    "浦和红钻": "Urawa Red Diamonds", "神户胜利": "Vissel Kobe", "横滨水手": "Yokohama F. Marinos",
    "川崎前锋": "Kawasaki Frontale", "墨尔本城": "Melbourne City FC", "墨胜利": "Melbourne Victory",
    "阿德莱德": "Adelaide United FC", "纽喷气机": "Newcastle Jets", "利兹联": "Leeds United", "富勒姆": "Fulham",
    "SBV精英": "Excelsior", "阿尔克马": "AZ Alkmaar", "奈梅亨": "NEC Nijmegen", "海牙": "ADO Den Haag",
    "博洛尼亚": "Bologna", "巴列卡诺": "Rayo Vallecano", "门兴": "Borussia Mönchengladbach",
    "大阪钢巴": "Gamba Osaka", "柏太阳神": "Kashiwa Reysol", "鹿岛鹿角": "Kashima Antlers",
    "町田泽维": "Machida Zelvia", "马姆洛迪": "Mamelodi Sundowns",
    "埃因霍温": "PSV Eindhoven", "维迪斯": "Vitesse", "考文垂": "Coventry City",
})

# Match this competition's display names without overriding domestic aliases.
COMPETITION_NAMES = {
    '美职': {'温哥华': 'Vancouver Whitecaps', '新英格兰': 'New England Revolution'},
    '澳超': {'麦克阿瑟': 'Macarthur FC', '中央海岸': 'Central Coast Mariners FC',
           '西悉尼': 'Western Sydney Wanderers FC', '悉尼FC': 'Sydney FC', '布里斯班': 'Brisbane Roar FC'},
    '日职': {'清水鼓动': 'Shimizu S-Pulse', '东京绿茵': 'Tokyo Verdy 1969'},
    '英超': {'伊普斯': 'Ipswich Town'},
    '英冠': {
        '谢菲联': 'Sheffield United', '米堡': 'Middlesbrough', '博尔顿': 'Bolton Wanderers',
        '德比郡': 'Derby County', '斯托克城': 'Stoke City', '雷克斯': 'Wrexham',
        '诺维奇': 'Norwich City', '斯旺西': 'Swansea City', '加的夫城': 'Cardiff City',
        '米尔沃尔': 'Millwall', '布莱克本': 'Blackburn Rovers', '林肯城': 'Lincoln City',
        '西布罗姆': 'West Bromwich Albion', '查尔顿': 'Charlton Athletic', '南安普敦': 'Southampton',
    },
    '葡超': {'里奥阿维': 'Rio Ave', '法马利康': 'FC Famalicao', '埃斯托里': 'Estoril',
           '马里迪莫': 'Maritimo', '布拉加': 'Braga', '阿罗卡': 'Arouca', '葡国民': 'C.D. Nacional'},
    '欧协联': {
        '贝红星': 'Red Star Belgrade', '特拉布宗': 'Trabzonspor',
        '特温特': 'FC Twente', '阿拉木图': 'Kairat Almaty',
        '中日德兰': 'FC Midtjylland', '斯海杜克': 'Hajduk Split',
        '亚特兰大': 'Atalanta', '米亚尔比': 'Mjällby AIF',
        '北西兰': 'FC Nordsjælland', '库奥皮奥': 'KuPS Kuopio',
        '摩纳哥': 'AS Monaco', '红色小鬼': 'Lincoln Red Imps',
        '根特': 'KAA Gent', '布兰': 'SK Brann',
        '阿贾克斯': 'Ajax Amsterdam', '赫塔费': 'Getafe',
    },
}


def verified_teams(row, event, game):
    """Match only one home/away pair, with stronger IDs for cross-league feeds."""
    contestants = game.get('competitors') or []
    if (len(contestants) != 2 or event.get('timeValid') is False or game.get('timeValid') is False
            or not all(isinstance(t, dict) and isinstance(t.get('team'), dict) for t in contestants)):
        return {}
    teams = {t.get('homeAway'): t for t in contestants}
    if set(teams) != {'home', 'away'}:
        return {}
    local_names = COMPETITION_NAMES.get(row.get('league'), {})
    for key, item in teams.items():
        name = row.get(key + '_team')
        if not name or item['team'].get('displayName') != local_names.get(name, ALIASES.get(name, name)):
            return {}
    ids = [str(t['team'].get('id') or '') for t in contestants]
    if any(ids) and (not all(i.isdecimal() for i in ids) or ids[0] == ids[1]):
        return {}
    if (LEAGUES.get(row.get('league')) in ('all', 'uefa.europa.conf')
            and (not all(ids) or not str(event.get('id') or '').isdecimal())):
        return {}
    return teams


def fetch_events(league, day):
    """Callers pass a UTC day. An MLS night game can be filed on the preceding day."""
    events = _board(league, day)
    if LEAGUES[league] == 'usa.1':
        previous = (date.fromisoformat(day) - timedelta(days=1)).isoformat()
        for event in _board(league, previous):
            if event not in events:  # disagreements must still fail the unique-match check
                events.append(event)
    return events


def _board(league, day):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{LEAGUES[league]}/scoreboard"
    params = dict(dates=day.replace('-', ''))
    if LEAGUES[league] == 'all':
        params['limit'] = 120
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    events = response.json()["events"]
    if not isinstance(events, list):
        raise ValueError("Unexpected scoreboard")
    return events


def match_result(row, events, observed_at):
    kickoff = kickoff_time(row)
    matches = []
    if not kickoff:
        return None
    for event in events:
        for competition in event.get("competitions", []):
            status = competition.get("status", {}).get("type", {})
            if (parse_time(competition.get("date") or event.get("date")) != kickoff or
                status.get("completed") is not True or status.get("name") != "STATUS_FULL_TIME"):
                continue
            teams = verified_teams(row, event, competition)
            if not teams:
                continue
            names = {k: teams[k]["team"]["displayName"] for k in teams}
            scores = [str(teams[k].get("score")) for k in ("home","away")]
            event_id = str(event.get("id", ""))
            if not event_id.isdecimal() or not all(s.isdecimal() for s in scores):
                continue
            matches.append({**{k: row[k] for k in ("league", "home_team", "away_team")},
                            "kickoff_at": kickoff.isoformat(),
                            "period":"90min", "source":"espn", "espn_id":event_id,
                            "provider_teams":names, "actual_score":"-".join(scores),
                            "published_at":observed_at, "source_url":f"https://www.espn.com/soccer/match/_/gameId/{event_id}"})
    return matches[0] if len(matches) == 1 else None
