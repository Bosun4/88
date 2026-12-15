"""Reproduce zero-goal and matrix comparisons offline from first prematch locks."""
import argparse
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from .draw_evidence import count_one_one, count_rewrite, count_zero, matrix_to_draw, rewrite_counts, zero_counts
from .fixture_identity import kickoff_time, parse_time
from .linked_markets import verified_observations, prior_quotes
from .goal_anchors import summarize_anchors
from .league_patterns import TRACKED, compare_league, league_rows


def review(entries, games, cutoff, since=None, before=None, league=None):
    locks = {e['entry_sha256']: e for e in entries if e.get('strict_forward') and e.get('entry_sha256')}
    observations = verified_observations(entries, games)
    history = prior_quotes(entries)
    prices = {digest: totals for _, _, _, _, totals, digest in history}
    rows = league_rows(entries, history, observations, cutoff, since, before)
    comparisons = [compare_league(rows, source, name) for source in sorted({row[1] for row in rows})
                   for name in TRACKED if not league or name == league]
    samples, published = [], 0
    zero, shifts, one_one, seen = zero_counts(), rewrite_counts(), {}, set()
    for digest, e in locks.items():
        r = e['prediction_snapshot']
        kickoff, locked = kickoff_time(r), parse_time(e['locked_at_utc'])
        if (not kickoff or not locked or not locked < kickoff <= cutoff or
                (since and kickoff < since) or (before and kickoff >= before) or
                (league and r.get('league') != league) or e['fixture_key'] in seen):
            continue
        seen.add(e['fixture_key'])
        finals = {s for when,s in observations.get(digest, ()) if when <= cutoff}
        if len(finals) != 1:
            continue
        actual = finals.pop()
        pred = r.get('prediction') or {}
        if digest in prices:
            count_zero(zero, prices[digest]['0'], actual)
            samples.append((prices[digest], actual))
            if (pred.get('linked_markets') or {}).get('goal_anchors') and not e.get('is_abstain'):
                published += 1
        case = pred.get('score_scenarios') or {}
        if not e.get('is_abstain') and case.get('policy') == 'joint-refine-v30':
            count_rewrite(shifts, matrix_to_draw(case), actual)
            count_one_one(one_one, r, locked, actual)
    return {'league_reviews': comparisons, 'zero_price_review': zero, 'matrix_to_draw': shifts, 'published_one_one': one_one,
            'anchor_review': summarize_anchors(samples), 'published_anchor_samples': published}


def timestamp(value):
    if not (stamp := parse_time(value)):
        raise argparse.ArgumentTypeError('Timezone-aware timestamp required')
    return stamp


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', required=True, type=timestamp, help='Latest result observation to include')
    parser.add_argument('--since', type=timestamp, help='Optional inclusive kickoff boundary')
    parser.add_argument('--before', type=timestamp, help='Exclusive kickoff boundary, independent of observation date')
    parser.add_argument('--league', help='Only this exact competition name')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    games = [g for f in sorted((root/'reports').glob('market-comparison-*.json')) for g in json.loads(f.read_bytes())]
    latest = json.loads((root/'data/predictions.json').read_bytes()).get('runtime', {}).get('scenario_review', {})
    for report in (latest, json.loads((root/'data/forward_review.json').read_bytes())):
        if report.get('scope') == 'strict_forward':
            games.extend(report['games'])
    print(json.dumps(review(read_verified_entries(root/'data/forward_ledger.jsonl'), games, args.as_of,
                            args.since, args.before, args.league),
                     indent=2))
