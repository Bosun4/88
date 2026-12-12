"""Replay the two fixed secondary-score rules using only already observed match results."""
import argparse
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from .fixture_identity import parse_time
from .research_data import markets
from .secondary_score import VERSION, count_case, decide, empty_counts, side_candidates


def replay(entries, games):
    by_hash = {e.get('entry_sha256'):e for e in entries if e.get('strict_forward')}
    rows, seen = [], set()
    for game in games:
        entry = by_hash.get(game['lock_hash'])
        if not entry or entry['fixture_key'] != game['fixture_key'] or entry['fixture_key'] in seen:
            raise ValueError('Result does not identify a unique verified lock')
        row = entry['prediction_snapshot']
        pred = row['prediction']
        if pred.get('is_abstain'):
            continue
        if pred.get('predicted_score') != game['primary']:
            raise ValueError('Settlement primary differs from the locked forecast')
        lock, kickoff, observed = map(parse_time, (entry['locked_at_utc'], row['kickoff_at'], game['observed_at']))
        if not lock or not kickoff or not observed or not lock < kickoff < observed:
            raise ValueError('Invalid forecast or settlement time')
        seen.add(entry['fixture_key'])
        case = pred.get('score_scenarios') or {}
        recorded = case.get('secondary_review') or {}
        if recorded.get('version') == VERSION:
            baseline, candidates = recorded['baseline'], recorded['candidates']
        else:
            baseline, candidates = game['primary'], side_candidates(pred, markets(row))
        rows.append({'fixture':entry['fixture_key'], 'lock':lock, 'observed':observed, 'baseline':baseline,
                     'candidates':candidates, 'actual':game['actual_score'], 'recorded':recorded.get('version') == VERSION})
    # An observation may arrive out of kickoff order. Locks sharing a time see the same history.
    observations = iter(sorted(rows, key=lambda r:r['observed']))
    due = next(observations, None)
    history = empty_counts()
    results = []
    for row in sorted(rows, key=lambda r:r['lock']):
        while due and due['observed'] < row['lock']:
            count_case(history, due['baseline'], due['candidates'], due['actual'])
            due = next(observations, None)
        method = decide(row['candidates'], history)
        chosen = row['candidates'][method]['score'] if method else row['baseline']
        results.append({**row, 'method':method, 'chosen':chosen})
    return results


def summary(rows):
    counts = empty_counts()
    for row in rows:
        count_case(counts, row['baseline'], row['candidates'], row['actual'])
    return {'fixtures':len(rows), 'baseline_hits':sum(r['baseline'] == r['actual'] for r in rows),
            'replay_hits':sum(r['chosen'] == r['actual'] for r in rows),
            'changes':sum(r['baseline'] != r['chosen'] for r in rows),
            'recorded_before_kickoff':sum(r['recorded'] for r in rows), 'paired_candidates':counts}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--split', help='Optional timezone-aware lock-time boundary for reporting separate cohorts')
    args = parser.parse_args()
    split = parse_time(args.split) if args.split else None
    if args.split and not split:
        parser.error('--split requires an ISO timestamp with a timezone')
    review = json.loads((args.data/'forward_review.json').read_bytes())
    rows = replay(read_verified_entries(args.data/'forward_ledger.jsonl'), review['games'])
    report = {'all':summary(rows)}
    if split:
        report.update(before=summary([r for r in rows if r['lock'] < split]),
                      since=summary([r for r in rows if r['lock'] >= split]))
    print(json.dumps(report, indent=2, ensure_ascii=False))
