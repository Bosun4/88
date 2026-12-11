"""Reconstruct June releases from the main first-parent history, without network or model calls."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess

from .fixture_identity import parse_time, prediction_rows
from .titan007 import BEIJING

ROOT = Path(__file__).resolve().parents[1]
REF = 'e86c292d70fbc80b40aba0c351d1de479a70f70b'
START = '2026-06-15T00:00:00+08:00'
END = '2026-07-01T00:00:00+08:00'
SEED = ROOT / 'reports/june-2026-verified-fixtures.json'
LABELS = ('home', 'draw', 'away')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def highest(row):
    probs = [row.get(k) for k in ('home_win_pct', 'draw_pct', 'away_win_pct')]
    if all(type(v) in (int, float) and 0 <= v <= 100 for v in probs) and sum(probs) > 0:
        return max(probs)
    return None


def releases():
    log = git('log', '--first-parent', '--reverse', '--format=%H %cI', '--since='+START,
              '--until='+END, REF, '--', 'data/predictions.json').decode()
    for line in log.splitlines():
        sha, published = line.split()
        if not parse_time(START) <= parse_time(published) < parse_time(END):
            continue
        try:
            payload = json.loads(git('show', sha+':data/predictions.json'))
        except (ValueError, UnicodeDecodeError):
            payload = None
        yield sha, published, payload


def audit(fixtures):
    by_pair = defaultdict(list)
    for f in fixtures:
        by_pair[(f['league'], f['home_team'], f['away_team'])].append(f)
    games, excluded, versions = defaultdict(list), Counter(), []
    for sha, stamp, payload in releases():
        release = {'sha': sha, 'published_at': stamp, 'eligible': 0, 'hits': 0, 'calls': 0}
        versions.append(release)
        if payload is None:
            release['invalid_json'] = True
            continue
        selected = {(r['league'], r['home_team'], r['away_team']) for r in payload.get('top4', [])}
        seen = set()
        for r in prediction_rows(payload):
            key = r['league'], r['home_team'], r['away_team']
            candidates = by_pair[key]
            if len(candidates) != 1:
                excluded['unmatched_or_ambiguous_rows'] += 1
                continue
            f = candidates[0]
            if key in seen:
                excluded['duplicate_rows'] += 1
                continue
            seen.add(key)
            update = datetime.fromisoformat(payload['update_time']).replace(tzinfo=BEIJING)
            kickoff = parse_time(f['kickoff_at'])
            if max(parse_time(stamp), update) >= kickoff:
                excluded['published_after_kickoff_rows'] += 1
                continue
            pred = r.get('prediction') or {}
            direction = pred.get('final_direction')
            called = not pred.get('is_abstain') and direction in LABELS
            home, away = map(int, f['actual']['score'].split('-'))
            outcome = 'home' if home > away else 'away' if home < away else 'draw'
            peak = highest(pred)
            prices = [r.get(k) for k in ('sp_home','sp_draw','sp_away')]
            favorite = None
            if all(type(v) in (float,int) and v > 1 for v in prices) and prices.count(min(prices)) == 1:
                favorite = LABELS[prices.index(min(prices))]
            row = {'fixture_id': f['match_id'], 'league': key[0], 'home': key[1], 'away': key[2],
                   'sha': sha, 'published_at': stamp, 'kickoff_at': f['kickoff_at'], 'outcome': outcome,
                   'score': f['actual']['score'], 'called': called, 'pick': direction, 'peak_pct': peak,
                   'in_band': peak is not None and 60 <= peak < 70, 'favorite': favorite,
                   'strict': r.get('is_strict_recommended') is True, 'top4': key in selected,
                   'hit': called and outcome == direction}
            games[f['match_id']].append(row)
            release['eligible'] += 1
            release['calls'] += called
            release['hits'] += row['hit']
    return games, dict(excluded), versions


def counts(rows):
    called = [r for r in rows if r['called']]
    return {'fixtures': len(rows), 'calls':len(called), 'hits':sum(r['hit'] for r in called)}


def original_band(fixtures):
    """Rebuild the old report's last archived forecast for each of its 23 named games."""
    report_ref = 'c1afb27'
    results = json.loads((ROOT / 'reports/actuals_worldcup_202606/actuals_worldcup_202606.json').read_text(encoding='utf8'))['results']
    verified = {(f['home_team'], f['away_team']): f for f in fixtures if f['league'] == '世界杯'}
    chosen = {}
    for filename in git('ls-tree', '-r', '--name-only', report_ref, 'data').decode().splitlines():
        if not filename.startswith('data/history_2026-06-'):
            continue
        payload = json.loads(git('show', report_ref + ':' + filename))
        stamp = datetime.fromisoformat(payload['update_time']).replace(tzinfo=BEIJING)
        for row in prediction_rows(payload):
            key = row['home_team'], row['away_team']
            if '||'.join(key) not in results or stamp >= parse_time(verified[key]['kickoff_at']):
                continue
            if key not in chosen or stamp > chosen[key][0]:
                chosen[key] = stamp, filename, row
    band = []
    for key, (_, filename, row) in chosen.items():
        pred = row['prediction']
        peak = highest(pred)
        if peak is None or not 60 <= peak < 70:
            continue
        # A file's internal time alone cannot prove it existed before kickoff.
        blob = git('rev-parse', report_ref + ':' + filename).strip()
        history = git('log','--first-parent','--reverse','--format=%H %cI',report_ref,'--',filename)
        sha, published = next(line.split() for line in history.decode().splitlines()
                              if git('rev-parse',line.split()[0]+':'+filename).strip() == blob)
        f = verified[key]
        if parse_time(published) >= parse_time(f['kickoff_at']):
            raise ValueError(f'Original forecast was late for {key}')
        band.append({'home': key[0], 'away': key[1], 'peak_pct': peak, 'pick':pred['final_direction'],
                     'score':f['actual']['score'], 'original_actual':results['||'.join(key)],
                     'archived_confidence':pred.get('confidence'), 'match_id':f['match_id'],
                     'archive_url':f'https://github.com/Bosun4/88/blob/{sha}/{filename}',
                     'published_at':published})
    return sorted(band, key=lambda r: r['published_at'])


def summarize(games):
    summary = {}
    for side, index in [('first', 0), ('last', -1)]:
        rows = [values[index] for values in games.values()]
        band = [r for r in rows if r['in_band']]
        summary[side] = {'all': counts(rows), 'strict': counts([r for r in rows if r['strict']]),
                         'top4': counts([r for r in rows if r['top4']]), 'band': counts(band)}
        for label in ('世界杯', '芬超'):
            group = [r for r in rows if r['league']==label]
            summary[side][label] = {'all':counts(group), 'band':counts([r for r in group if r['in_band']])}
        # Original report covers games through 17 June. Use its exact fixture IDs for overlap.
        overlap = {k for k in json.loads((ROOT / 'reports/actuals_worldcup_202606/actuals_worldcup_202606.json').read_text(encoding='utf8'))['results']}
        summary[side]['world_band_outside_original'] = counts([r for r in band if r['league']=='世界杯' and
                                                               f"{r['home']}||{r['away']}" not in overlap])
        comparable = [r for r in band if r['called'] and r['favorite']]
        summary[side]['band_with_market'] = {'samples':len(comparable), 'model_hits':sum(r['hit'] for r in comparable),
                                             'favorite_hits':sum(r['favorite']==r['outcome'] for r in comparable)}
    return summary


if __name__ == '__main__':
    fixtures = json.loads(SEED.read_text(encoding='utf8'))['matches']
    games, excluded, versions = audit(fixtures)
    print(json.dumps({'original_band':original_band(fixtures), 'summary':summarize(games), 'excluded':excluded, 'versions':versions,
                      'first_predictions':[v[0] for v in games.values()],
                      'last_predictions':[v[-1] for v in games.values()]}, ensure_ascii=False, indent=2))
