"""Reconcile a saved review against the signed records, without writing to the ledger."""
import argparse
from collections import Counter
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from scripts.fixture_identity import parse_time
from scripts.joint_refine import supported_draw
from scripts.metrics_ledger import normalize_score
from scripts.research_data import odds
from scripts.secondary_score import outcome


def total(score):
    return sum(map(int, score.split('-')))


def inspect_snapshot(packet, entries):
    review = packet['runtime']['scenario_review']
    if review['scope'] != 'strict_forward':
        raise ValueError('expected a forward review')
    locks = {entry['entry_sha256']: entry for entry in entries}
    seen, counts = set(), Counter()
    groups = {k: Counter() for k in ('0', '4', '5', '6', '7+')}
    for game in review['games']:
        key = game['fixture_key']
        lock = locks[game['lock_hash']]
        row = lock['prediction_snapshot']
        pred = row['prediction']
        case = pred['score_scenarios']
        primary, gpt, actual = (normalize_score(game[k]) for k in ('primary', 'gpt', 'actual_score'))
        if (key in seen or lock['fixture_key'] != key or not lock['strict_forward']
                or not actual or not primary or not gpt or game['period'] != '90min'
                or parse_time(game['locked_at']) != parse_time(lock['locked_at_utc'])
                or not parse_time(game['locked_at']) < parse_time(game['kickoff_at'])
                < parse_time(game['observed_at']) <= parse_time(review['as_of'])
                or primary != pred['predicted_score'] or gpt != case['gpt']):
            raise ValueError('inconsistent lock or settlement: ' + key)
        seen.add(key)
        counts['n'] += 1
        counts['actual_four_plus'] += total(actual) >= 4
        prices = pred.get('market_quotes') or {}
        goals = prices.get('total_goals') or {}
        for band, limit in [('0', 11), ('4', 5.25), ('5', 10), ('6', 13), ('7+', 23)]:
            price = odds(goals.get(band))
            if price and price < limit:
                group = groups[band]
                group['n'] += 1
                group['exact_band'] += (total(actual) >= 7 if band == '7+' else total(actual) == int(band))
                group['four_plus'] += total(actual) >= 4
                group['under_three'] += total(actual) <= 2
                group['five_or_six'] += total(actual) in (5, 6)
        baseline = case.get('secondary_review') or {}
        matrix = baseline.get('baseline', case['primary'])
        source = baseline.get('baseline_selection', case.get('selection'))
        changed = matrix != gpt and source == 'matrix_mode'
        counts['direct_matrix_changes'] += changed
        counts['direct_to_one_one'] += changed and matrix == '1-1'
        samples = (pred.get('score_comparison') or {}).get('one_one_evidence') or {}
        veto = (source in ('matrix_mode', 'reviewed_challenger') and matrix == '1-1' and gpt != matrix
                and not supported_draw(samples, prices.get('correct_score') or {}) and matrix == primary)
        replayed = gpt if veto else primary
        counts['veto'] += veto
        counts['rescued'] += replayed == actual and primary != actual
        counts['lost'] += replayed != actual and primary == actual
        for name, score in [('primary', primary), ('gpt', gpt), ('draw_gate_only', replayed)]:
            counts[name + '_exact'] += score == actual
            counts[name + '_direction'] += outcome(score) == outcome(actual)
            counts[name + '_four_plus'] += total(score) >= 4
            counts[name + '_four_plus_exact'] += score == actual and total(actual) >= 4
        ranked = [primary, *game['ranked_alternatives']]
        risks = game['risk_scores']
        counts['ranked_slots'] += len(ranked)
        counts['ranked_hits'] += actual in ranked
        counts['risk_slots'] += len(risks)
        counts['risk_hits'] += actual in risks
        counts['risk_first'] += bool(risks) and actual == risks[0]
        counts['risk_present'] += bool(risks)
    if len(seen) != review['settled']:
        raise ValueError('incomplete result set')
    return {'snapshot': packet['update_time'], 'counts': dict(counts), 'bands': groups}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--snapshot', type=Path, default=Path('data/predictions.json'))
    source.add_argument('--review', type=Path, help='Audit a later settlement without editing the prediction file.')
    parser.add_argument('--ledger', type=Path, default=Path('data/forward_ledger.jsonl'))
    args = parser.parse_args()
    packet = json.loads((args.review or args.snapshot).read_bytes())
    if args.review:
        packet = {'runtime': {'scenario_review': packet}, 'update_time': packet['as_of']}
    result = inspect_snapshot(packet, read_verified_entries(str(args.ledger)))
    print(json.dumps(result, ensure_ascii=False, indent=2))
