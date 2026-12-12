"""Reproduce zero-goal and matrix comparisons offline from first prematch locks."""
import argparse
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from .draw_evidence import count_one_one, count_rewrite, count_zero, matrix_to_draw, rewrite_counts, zero_counts
from .fixture_identity import kickoff_time, parse_time
from .linked_markets import observed_results, prior_quotes


def review(entries, games, cutoff, since=None):
    locks = {e['entry_sha256']: e for e in entries if e.get('strict_forward') and e.get('entry_sha256')}
    matched = []
    for g in games:
        e = locks.get(g.get('lock_hash'))
        if not e:
            continue
        r = e['prediction_snapshot']
        if (not kickoff_time(r) or kickoff_time(r) != (kickoff_time(g) or parse_time(g.get('kickoff')))
                or any(g.get(k) is not None and g[k] != v for k,v in (
                    ('fixture_key', e['fixture_key']), ('league', r.get('league')),
                    ('home_team', r.get('home_team')), ('home', r.get('home_team')),
                    ('away_team', r.get('away_team')), ('away', r.get('away_team'))))):
            continue
        matched.append(g)
    observations = observed_results(matched)
    prices = {digest: totals['0'] for _, _, _, _, totals, digest in prior_quotes(entries)}
    zero, shifts, one_one, seen = zero_counts(), rewrite_counts(), {}, set()
    for digest, e in locks.items():
        r = e['prediction_snapshot']
        kickoff, locked = kickoff_time(r), parse_time(e['locked_at_utc'])
        if (not kickoff or not locked or not locked < kickoff <= cutoff or
                (since and kickoff < since) or e['fixture_key'] in seen):
            continue
        seen.add(e['fixture_key'])
        finals = {s for when,s in observations.get(digest, ()) if when <= cutoff}
        if len(finals) != 1:
            continue
        actual = finals.pop()
        count_zero(zero, prices.get(digest), actual)
        pred = r.get('prediction') or {}
        case = pred.get('score_scenarios') or {}
        if not e.get('is_abstain') and case.get('policy') == 'joint-refine-v30':
            count_rewrite(shifts, matrix_to_draw(case), actual)
            count_one_one(one_one, r, locked, actual)
    return {'zero_price_review': zero, 'matrix_to_draw': shifts, 'published_one_one': one_one}


def timestamp(value):
    if not (stamp := parse_time(value)):
        raise argparse.ArgumentTypeError('Timezone-aware timestamp required')
    return stamp


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', required=True, type=timestamp, help='Latest result observation to include')
    parser.add_argument('--since', type=timestamp, help='Optional inclusive kickoff boundary')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    games = [g for f in sorted((root/'reports').glob('market-comparison-*.json')) for g in json.loads(f.read_bytes())]
    latest = json.loads((root/'data/predictions.json').read_bytes()).get('runtime', {}).get('scenario_review', {})
    for report in (latest, json.loads((root/'data/forward_review.json').read_bytes())):
        if report.get('scope') == 'strict_forward':
            games.extend(report['games'])
    print(json.dumps(review(read_verified_entries(root/'data/forward_ledger.jsonl'), games, args.as_of, args.since),
                     indent=2))
