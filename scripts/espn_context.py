"""Fill gaps using only ESPN records available when the prematch packet is built."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

from .espn_results import LEAGUES, fetch_events, verified_teams
from .espn_prematch import endpoint as summary_url, read_summary
from .fixture_identity import kickoff_time, parse_time
from .research_data import recent_form


def fixture_teams(match, events):
    fixture = _fixture(match, events)
    return fixture[0] if fixture else {}


def _fixture(match, events):
    kickoff = kickoff_time(match)
    if not kickoff:
        return None
    hits = []
    for event in events:
        for game in event.get("competitions", []):
            status = game.get("status", {}).get("type", {})
            if (parse_time(game.get("date") or event.get('date')) != kickoff
                    or status.get('name') != 'STATUS_SCHEDULED' or status.get('completed')):
                continue
            teams = verified_teams(match, event, game)
            if teams and all(t['team'].get('id') for t in teams.values()):
                ids = {side: str(t['team']['id']) for side, t in teams.items()}
                event_id = str(event.get('id') or '')
                if str(game.get('id', event_id)) != event_id:
                    event_id = ''
                hits.append((ids, event_id))
    return hits[0] if len(hits) == 1 else None


def read_schedule(team_id, future):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/all/teams/{team_id}/schedule"

    def load(params):
        response = requests.get(url, params=params, timeout=6)
        response.raise_for_status()
        data = response.json()
        if (not isinstance(data, dict) or str((data.get("team") or {}).get("id")) != team_id
                or not isinstance(data.get("events"), list)):
            raise ValueError("unverified_schedule_identity")
        return data["events"], {"source": "espn", "source_url": response.url,
                                "captured_at": datetime.now(timezone.utc).isoformat()}

    events, proof = load({"fixture": "true"} if future else {})
    # Some clubs have no default competition. Ask for the explicit season once,
    # only on a valid empty history, and retain that response's own timestamp.
    if not events and not future:
        return load({'season': datetime.now(timezone.utc).year})
    return events, proof


def schedule_facts(events, team_id, proof, kickoff, future):
    observed = parse_time(proof["captured_at"])
    if not observed or not observed < kickoff:
        return None
    history, following = [], []
    for event in events:
        if not isinstance(event, dict):
            continue
        for game in event.get("competitions", []):
            sides = {t.get("homeAway"): t for t in game.get("competitors", [])}
            if len(game.get("competitors", [])) != 2 or set(sides) != {"home","away"}:
                continue
            teams = {s: {"id": str(t["team"]["id"]), "name": t["team"].get("displayName")} for s,t in sides.items()}
            own = [s for s,t in teams.items() if t["id"] == team_id]
            when = parse_time(game.get("date"))
            if not when or len(own) != 1 or not str(event.get("id","")).isdigit():
                continue
            opponent = teams["away" if own[0] == "home" else "home"]
            status = game.get("status", {}).get("type", {})
            if future:
                if (kickoff < when and status.get("name") == "STATUS_SCHEDULED"
                        and event.get("timeValid") is not False and opponent["name"]):
                    following.append((when, {"opponent": opponent["name"], "venue_side": own[0],
                                      "competition": event.get("league", {}).get("name"), "kickoff_at": when.isoformat(),
                                      "hours_after_kickoff": round((when-kickoff).total_seconds()/3600, 2), **proof}))
            elif status.get("name") == "STATUS_FULL_TIME" and status.get("completed") is True:
                scores = {s: (t.get("score") or {}).get("displayValue") for s,t in sides.items()}
                if all(str(v).isdigit() for v in scores.values()):
                    history.append({"fixture":{"id": "espn:" + str(event["id"]), "date": when.isoformat(),
                                    "status":{"short":"FT"}}, "teams": teams, "league": event.get("league") or {},
                                    "score":{"fulltime":{s:int(v) for s,v in scores.items()}}})
    if future:
        return min(following, key=lambda item:item[0])[1] if following else None
    return recent_form(history, team_id, observed, proof, kickoff)


def fill_missing_context(matches, *, standings=False, summaries=False, schedules=True):
    """Bound concurrency, share league/day schedules, and isolate provider or identity failures."""
    now = datetime.now(timezone.utc)
    rows = []
    for match in matches:
        if summaries:
            match.pop('espn_prematch', None)
            match.pop('espn_event_id', None)
        kickoff = kickoff_time(match)
        if not kickoff or kickoff <= now:
            continue
        if match.get('league') not in LEAGUES:
            match.setdefault('collection_diagnostics', []).append({'source': 'espn', 'status': 'unsupported_league'})
            continue
        rows.append(match)
    def read(function, *args):
        try:
            return function(*args), None
        except requests.HTTPError as exc:
            return None, f'http_{exc.response.status_code}' if exc.response is not None else 'http_error'
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return None, type(exc).__name__

    with ThreadPoolExecutor(max_workers=4) as pool:
        boards = {}
        for m in rows:
            slot = (m["league"], kickoff_time(m).date().isoformat())
            if slot not in boards:
                boards[slot] = pool.submit(read, fetch_events, *slot)
        from scripts.espn_table import endpoint, load_table, bind
        tables = {lg:pool.submit(read, load_table, lg) for lg in {r['league'] for r in rows}
                  if standings and endpoint(lg)}
        requests_by_team, jobs, summaries_due = {}, [], []
        for m in rows:
            diagnostics = m.setdefault("collection_diagnostics", [])
            events, error = boards[m["league"], kickoff_time(m).date().isoformat()].result()
            fixture, malformed = read(_fixture, m, events or [])
            if not fixture:
                diagnostics.append({"source":"espn", "status":error or malformed or "fixture_not_uniquely_matched"})
                continue
            ids, event_id = fixture
            m['espn_ids'] = ids
            if summaries:
                m['espn_event_id'] = event_id
                if summary_url(m):
                    summaries_due.append((m, pool.submit(read, read_summary, m)))
                else:
                    diagnostics.append({'source':'espn','field':'summary','status':'missing_event_or_competition'})
            if m['league'] in tables:
                packet, failure = tables[m['league']].result()
                note, issue = read(bind, m, ids, packet) if packet else (None, None)
                if note:
                    m['espn_standings'] = note
                else:
                    diagnostics.append({'source':'espn','field':'standings','status':failure or issue or 'unverified_table'})
            if not schedules:
                continue
            for side, team_id in ids.items():
                for future in (True, False):
                    if not future and ((m.get("recent_form") or {}).get(side) or {}).get("available"):
                        continue
                    key = (team_id, future)
                    if key not in requests_by_team:
                        requests_by_team[key] = pool.submit(read, read_schedule, *key)
                    jobs.append((m, side, key))
        for m, job in summaries_due:
            packet, issue = job.result()
            if packet:
                m['espn_prematch'] = packet
            lines, lineups = bool(packet and packet['american']), bool(packet and packet['lineups'])
            m['collection_diagnostics'].append({'source': 'espn', 'field': 'summary',
                'status': issue or ('ok' if lines and lineups else 'partial' if lines or lineups else 'no_verified_record'),
                'lines': lines, 'lineups': lineups})
        for m, side, key in jobs:
            team_id, future = key
            packet, error = requests_by_team[key].result()
            if packet:
                events, proof = packet
                value, error = read(schedule_facts, events, team_id, proof, kickoff_time(m), future)
                if value and (future or value.get("available")):
                    m.setdefault("next_schedule" if future else "recent_form", {})[side] = value
                    continue
            m["collection_diagnostics"].append({"source":"espn", "side":side,
                "field":"next_schedule" if future else "recent_form", "status":error or "no_verified_record"})
