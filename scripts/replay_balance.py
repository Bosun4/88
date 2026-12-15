"""Replay fixed-length rankings and separate new forward decisions from old snapshots."""
import argparse
import json
from collections import Counter
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from . import score_balance as balance
from .fixture_identity import parse_time
from .linked_markets import prior_quotes, verified_observations
from .research_data import markets
from .review_draws import timestamp


def load_games(root):
    games = [game for path in sorted((root / 'reports').glob('market-comparison-*.json'))
             for game in json.loads(path.read_bytes())]
    for name in ('predictions.json', 'forward_review.json'):
        path = root / 'data' / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_bytes())
        report = payload.get('runtime', {}).get('scenario_review', {}) if name == 'predictions.json' else payload
        if report.get('scope') == 'strict_forward':
            games.extend(report.get('games', []))
    return games


def replay(entries, games, cutoff, since=None, before=None, league=None):
    observed = verified_observations(entries, games)
    index = {entry['entry_sha256']: entry for entry in entries if entry.get('entry_sha256')}
    curves, changes = [], []
    shapes, leagues = {}, {}
    forward, replayed, trial = (balance.empty_results() for _ in range(3))
    by_score = balance.empty_results(balance.GROUPS)
    settled_times = []
    counts = dict.fromkeys(('eligible', 'settled', 'baseline_n', 'primary_hits', 'before_hits',
                            'after_hits', 'changed', 'gained', 'lost', 'published_n'), 0)
    for key, source, name, kickoff, totals, digest in prior_quotes(entries):
        if (not source or kickoff >= cutoff or (since and kickoff < since) or
                (before and kickoff >= before) or (league and league != name)):
            continue
        counts['eligible'] += 1
        finals = {score for when, score in observed.get(digest, ()) if when <= cutoff}
        if len(finals) != 1:
            continue
        actual = finals.pop()
        counts['settled'] += 1
        settled_times.append(kickoff)
        curves.append((totals, actual))
        entry = index[digest]
        row = entry['prediction_snapshot']
        quotes = markets(row)
        goals = balance.goal_count(actual)
        stats = leagues.setdefault(name, Counter())
        stats.update(n=1, small=int(goals <= 2), nil_nil=int(goals == 0), four=int(goals == 4),
                     five_plus=int(goals > 4), five_six=int(goals in (5, 6)), seven_plus=int(goals >= 7))
        shape = shapes.setdefault(balance.strength(quotes['result']), Counter())
        shape.update(n=1, four=int(goals == 4), two_two=int(actual == '2-2'),
                     split=int(actual in ('3-1', '1-3', '4-0', '0-4')))
        pred = row.get('prediction') or {}
        case = pred.get('score_scenarios') or {}
        locked = parse_time(entry.get('locked_at_utc'))
        stamp = parse_time(pred.get('analysis_cutoff'))
        primary = balance.normalize_score(pred.get('predicted_score'))
        original = balance.ranked_scores(pred.get('top3'))
        if (entry.get('is_abstain') or pred.get('is_abstain') or case.get('policy') != 'joint-refine-v30'
                or not stamp or stamp > locked or not balance.valid_snapshot(row, stamp)
                or len(original) < 2 or len(original) != len(pred['top3']) or original[0] != primary):
            continue
        if 'price_balance' in case or 'price_profile' in (pred.get('linked_markets') or {}):
            saved = balance.published_audit(pred, row, locked, quotes)
            if saved:
                counts['published_n'] += 1
                balance.count_result(forward, saved, actual)
            continue
        counts['baseline_n'] += 1
        counts['primary_hits'] += primary == actual
        audit = balance.make_audit(pred, quotes, row)
        after = audit['after'] if audit else original
        counts['before_hits'] += actual in original
        counts['after_hits'] += actual in after
        if not audit or not audit['candidate']:
            continue
        balance.count_result(replayed, audit, actual, by_score)
        balance.count_result(trial, {**audit, 'after': audit['trial']}, actual)
        if original != after:
            counts['changed'] += 1
            counts['gained'] += actual in after and actual not in original
            counts['lost'] += actual in original and actual not in after
            changes.append({'fixture': key, 'lock': digest, 'league': name, 'home': row.get('home_team'),
                            'away': row.get('away_team'), 'before': original, 'after': after, 'actual': actual})
    return {'as_of': cutoff.isoformat(), 'version': balance.VERSION, 'counts': counts,
            'kickoff_start': min(settled_times).isoformat() if settled_times else None,
            'kickoff_end': max(settled_times).isoformat() if settled_times else None,
            'replayed_by_score': by_score,
            'price_groups': balance.price_groups(curves), 'leagues': leagues, 'shape': shapes,
            'replayed': replayed, 'trial_only': trial, 'published': forward, 'changed_cases': changes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', required=True, type=timestamp)
    parser.add_argument('--since', type=timestamp)
    parser.add_argument('--before', type=timestamp)
    parser.add_argument('--league')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(replay(read_verified_entries(root / 'data/forward_ledger.jsonl'), load_games(root),
                            args.as_of, args.since, args.before, args.league), ensure_ascii=False, indent=2))
