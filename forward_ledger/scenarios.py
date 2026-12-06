"""Compare the three saved scores on the same strictly pre-kickoff fixture set."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from scripts import auto_actuals
from scripts.team_names import TEAM_NAME_MAPPING
from scripts.fixture_identity import kickoff_time, match_actual, parse_time
from scripts.metrics_ledger import normalize_score
from scripts.research_data import ResearchStore, valid_url

POLICY = 'joint-refine-v30'


def summarize(entries, results, cutoff):
    known = [r for r in results if r.get('period') == '90min' and valid_url(r.get('source_url'))
             and (observed := parse_time(r.get('published_at'))) and observed <= cutoff
             and normalize_score(r.get('actual_score'))]
    hits = dict.fromkeys(('primary', 'gpt', 'challenger'), 0)
    games, pending, unpaired = [], 0, 0
    seen = set()
    for entry in entries:
        key = entry.get('fixture_key')
        if not key or key in seen or not entry.get('strict_forward'):
            continue
        seen.add(key)
        row = entry.get('prediction_snapshot') or {}
        pred = row.get('prediction') or {}
        case = pred.get('score_scenarios') or {}
        if case.get('policy') != POLICY or pred.get('is_abstain'):
            continue
        scores = {'primary': normalize_score(pred.get('predicted_score')),
                  'gpt': normalize_score(case.get('gpt')),
                  'challenger': normalize_score((case.get('challenger') or {}).get('score'))}
        if not all(scores.values()):
            unpaired += 1
            continue
        kickoff = kickoff_time(row)
        actual = match_actual(row, [r for r in known if kickoff and
                              parse_time(r['published_at']) >= kickoff + timedelta(minutes=90)])
        if not actual:
            pending += 1
            continue
        score = normalize_score(actual['actual_score'])
        for name, value in scores.items():
            hits[name] += (value == score)
        games.append({'fixture_key': key, 'lock_hash': entry['entry_sha256'],
                      **scores, 'actual_score': score, 'observed_at': actual['published_at'],
                      'source_url': actual['source_url']})
    return {'policy': POLICY, 'scope': 'strict_forward', 'as_of': cutoff.isoformat(),
            'samples': len(games), 'hits': hits, 'pending': pending, 'unpaired': unpaired,
            'games': games}


def collect(data_dir):
    """Recover earlier observations, then look up regulation results by exact date and team."""
    root = Path(data_dir)
    entries = read_verified_entries(root / 'forward_ledger.jsonl')
    previous = root / 'predictions.json'
    old = json.loads(previous.read_text(encoding='utf8')) if previous.exists() else {}
    observed = {(g.get('fixture_key'), g.get('lock_hash')): g
                for g in old.get('runtime', {}).get('scenario_review', {}).get('games', [])}
    results = []
    aliases = dict(TEAM_NAME_MAPPING)
    for name in ('team_aliases', 'team_aliases_big5'):
        file = root.parent / 'reports' / 'audit_backfill_20260531' / (name + '.json')
        if file.exists():
            aliases.update(auto_actuals.load_aliases(file))
    from scripts.config import API_FOOTBALL_KEY, API_FOOTBALL_BASE
    from scripts.fixture_identity import api_actual, event_date
    from scripts.self_learn import fetch_actual_results
    cache, unavailable = {}, []
    api_days = set()
    now = datetime.now(timezone.utc)
    store = ResearchStore(root / 'research' / 'history.sqlite')
    try:
        for record in store.records('result'):
            results.append({**record['identity'], 'actual_score': record['score'],
                            **{k: record[k] for k in ('period', 'published_at', 'source_url')}})
    finally:
        store.close()
    for entry in entries:
        row = entry.get('prediction_snapshot') or {}
        prediction = row.get('prediction') or {}
        scenario = prediction.get('score_scenarios') or {}
        if not entry.get('strict_forward') or scenario.get('policy') != POLICY or not scenario.get('challenger'):
            continue
        prior = observed.get((entry['fixture_key'], entry['entry_sha256']))
        if prior:
            results.append({**entry, 'period': '90min', 'actual_score': prior['actual_score'],
                            'published_at': prior['observed_at'], 'source_url': prior['source_url']})
        kickoff = kickoff_time(row)
        league = row.get('league')
        if prior or not kickoff or kickoff + timedelta(minutes=90) > now:
            continue
        if API_FOOTBALL_KEY and row.get('api_football_fixture_id'):
            api_days.add(event_date(row))
        if league not in auto_actuals.CODES:
            continue
        day = auto_actuals.result_event_date(row)
        season = auto_actuals.season_for_date(day)
        code = auto_actuals.CODES[league]
        if (code, season) not in cache:
            try:
                cache[code, season] = auto_actuals.fetch_csv(code, season)
            except (OSError, ValueError) as exc:
                unavailable.append({'league': league, 'season': season, 'error': type(exc).__name__})
                cache[code, season] = []
        home, away = (aliases.get(row.get(k), row.get(k)) for k in ('home_team', 'away_team'))
        dates = {datetime.fromisoformat(day).strftime(fmt) for fmt in ('%d/%m/%Y', '%d/%m/%y')}
        for item in cache[code, season]:
            if (item.get('Date') in dates and item.get('HomeTeam') == home and item.get('AwayTeam') == away):
                score = normalize_score(f"{item.get('FTHG')}-{item.get('FTAG')}")
                if score:
                    results.append({**entry, 'actual_score': score, 'period': '90min',
                                    'published_at': datetime.now(timezone.utc).isoformat(),
                                    'source_url': f'{auto_actuals.BASE}{season}/{code}.csv'})
    for day in sorted(api_days, reverse=True)[:7]:
        fixtures = fetch_actual_results(day)
        if not fixtures:
            unavailable.append({'day': day, 'source': 'api_football', 'error': 'empty_or_unavailable'})
        for fixture in fixtures:
            actual = api_actual(fixture)
            if actual:
                results.append({**actual, 'period': '90min', 'published_at': datetime.now(timezone.utc).isoformat(),
                                'source_url': f"{API_FOOTBALL_BASE}/fixtures?id={actual['fixture_id']}"})
    review = summarize(entries, results, datetime.now(timezone.utc))
    review['source_errors'] = unavailable
    return review
