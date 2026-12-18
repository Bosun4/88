"""Replay all forward locks. Run from repo root: python -m scripts.curve_report."""
from datetime import timedelta
from math import log
from pathlib import Path
import json

from forward_ledger.ledger import read_verified_entries
from scripts.adaptive_lines import BANDS, prior_sample
from scripts.fixture_identity import parse_time
from scripts.goal_peaks import LABELS, curve, peak_model, signals
from scripts.joint_score_matrix import solve_matrix
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.metrics_ledger import normalize_score
from scripts.research_data import markets


def evaluate(weights, actual):
    """Multiclass Brier sum, mean ranked probability score across 7 boundaries."""
    error = 0
    ranked = 0
    for i, weight in enumerate(weights):
        error += (weight - int(i == actual))**2
        if i < 7:
            ranked += (sum(weights[:i+1]) - int(actual <= i))**2
    return [round(x, 7) for x in (-log(max(weights[actual], 1e-15)), error, ranked/7)]


def band(score):
    return min(sum(map(int, score.split('-'))), 7)


def replay(prices, row, sample, fit):
    profile = curve(prices)
    result = signals(fit, prices)
    mode = profile['mode']
    peak = [LABELS.index(k) for k in result.get('peak_hits', [])]
    links = result.get('crossings', [])
    # A one-bin quote-only experiment, separate from production score ranking.
    adjacent = [i for i in peak if abs(i-mode) <= 1]
    step = next((LABELS.index(l['to']) for l in links if l['from'] == LABELS[mode]), None)
    probe = step if step is not None else min(adjacent, key=lambda i: (prices[LABELS[i]], i), default=mode)
    model = solve_matrix({'market_quotes': markets(row), 'give_ball': row.get('give_ball')})
    joint = None
    if model.get('available'):
        joint = [0.] * 8
        for (h, a), value in model['P'].items():
            joint[min(7, h+a)] += value
    return {'prior': len(sample), 'trained': bool(fit), 'curve': profile,
            'prices': [prices[k] for k in LABELS], 'peaks': peak, 'steps': links,
            'picks': {'mode': mode, 'median': profile['median'], 'centre': int(profile['centre']+.5),
                      'probe': probe, 'matrix': joint.index(max(joint)) if joint else None},
            'matrix': [round(v, 9) for v in joint] if joint else None}


def compare(rows, key):
    pairs = [(r['picks'][key], r['actual']) for r in rows if r['picks'][key] is not None]
    if not pairs:
        return {'n': 0}
    errors = [abs(x-y) for x, y in pairs]
    return {'n': len(pairs), 'exact': errors.count(0), 'near': sum(v <= 1 for v in errors),
            'mae': round(sum(errors)/len(pairs), 4)}


def report(root):
    entries = list(read_verified_entries(root/'data/forward_ledger.jsonl'))
    quotes = prior_quotes(entries)
    index = {item[-1]: item for item in quotes}
    review = json.loads((root/'data/forward_review.json').read_bytes())
    games = [g for file in sorted((root/'reports').glob('market-comparison-*.json'))
             for g in json.loads(file.read_bytes())] + review['games']
    observations = verified_observations(entries, games)
    # Settlement includes the latest observed score. Training always uses < cutoff.
    end = max([parse_time(review['as_of'])]+[t for obs in observations.values() for t, _ in obs])
    rows, excluded, fits = [], [], {}
    for entry in entries:
        row = entry['prediction_snapshot']
        digest = entry['entry_sha256']
        record = {key: entry.get(key) for key in ('league', 'home_team', 'away_team', 'kickoff_at')}
        record['id'] = digest
        if digest not in index:
            excluded.append({**record, 'reason': entry['lock_status'] if not entry['strict_forward'] else 'quote'})
            continue
        _, _, _, start, prices, _ = index[digest]
        lock = parse_time(entry['locked_at_utc'])
        cutoff = parse_time(row.get('analysis_cutoff')) or parse_time(row.get('captured_at'))
        if not cutoff or not parse_time(row['captured_at']) <= cutoff <= lock < start or not curve(prices):
            excluded.append({**record, 'reason': 'cutoff_or_price'})
            continue
        _, sample, _ = prior_sample(row, quotes, observations, cutoff)
        # Only identical dated prices AND observed outcomes share a fit.
        fingerprint = tuple((day, tuple(p[k] for k in LABELS), g) for day, p, g in sample)
        if fingerprint not in fits:
            fits[fingerprint] = peak_model(sample, BANDS)
        record.update(replay(prices, row, sample, fits[fingerprint]))
        record.update(cutoff=cutoff.isoformat(), source=row['source'], locked=lock.isoformat())
        score = None if entry.get('is_abstain') else normalize_score(entry.get('predicted_score'))
        record['original'] = score
        record['picks']['original'] = band(score) if score else None
        finals = {s for t, s in observations.get(digest, ()) if t <= end}
        final = next(iter(finals)) if len(finals) == 1 else None
        record.update(score=final, actual=band(final) if final else None,
                      observed=min(t for t,s in observations[digest] if s == final).isoformat() if final else None)
        if final:
            record['loss'] = {'market': evaluate(record['curve']['mass'], record['actual'])}
            if record['matrix']:
                record['loss']['matrix'] = evaluate(record['matrix'], record['actual'])
        rows.append(record)
    rows.sort(key=lambda r: (r['kickoff_at'],r['id']), reverse=True)
    settled = [r for r in rows if r['actual'] is not None]
    paired = [r for r in settled if r['matrix']]
    trained = [r for r in settled if r['trained']]
    keys = ('mode', 'median', 'centre', 'probe', 'matrix', 'original')
    losses = {k: [round(sum(r['loss'][k][i] for r in paired)/len(paired), 6) for i in range(3)]
              for k in ('market', 'matrix')} if paired else {}
    changed = [r for r in settled if r['picks']['probe'] != r['picks']['mode']]
    summary = {'locks': len(entries), 'eligible': len(rows), 'settled': len(settled), 'paired': len(paired),
               'trained': len(trained), 'missing': len(rows)-len(settled), 'loss': losses,
               'actual': [sum(r['actual']==i for r in settled) for i in range(8)],
               'all': {k: compare(settled,k) for k in keys},
               'with_history': {k: compare(trained,k) for k in ('mode','probe')},
               'changed': {k: compare(changed,k) for k in ('mode','probe')},
               'matrix_pair': {k: compare(paired,k) for k in ('mode','matrix')}}
    _, sample, _ = prior_sample({'source':'wencai'}, quotes, observations, end+timedelta(microseconds=1))
    return {'as_of': end.isoformat(), 'summary': summary, 'matches': rows, 'excluded': excluded,
            'latest': peak_model(sample, BANDS)}


if __name__ == '__main__':
    root = Path.cwd()
    data = report(root)
    (root/'assets/goal-curves.json').write_bytes((json.dumps(data, ensure_ascii=False,
        allow_nan=False, separators=(',', ':'))+chr(10)).encode('utf-8'))
    print(json.dumps(data['summary'], ensure_ascii=False, indent=2))
