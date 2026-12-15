"""Bind ESPN full-time results to a scheduled fixture using league, kickoff and both team names."""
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


def fetch_events(league, day):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{LEAGUES[league]}/scoreboard"
    response = requests.get(url, params={"dates": day.replace("-", "")}, timeout=10)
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
            teams = {t.get("homeAway"): t for t in competition.get("competitors", [])}
            if set(teams) != {"home", "away"}:
                continue
            names = {k: teams[k].get("team", {}).get("displayName") for k in teams}
            if any(names[k] != ALIASES.get(row.get(k+"_team"), row.get(k+"_team")) for k in teams):
                continue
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
