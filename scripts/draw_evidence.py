"""Prematch evidence and paired settlement counts. None of these select a score."""
from datetime import timedelta

try:
    from .goal_anchors import LIMITS
    from .fixture_identity import parse_time
    from .metrics_ledger import normalize_score
    from .research_data import odds, valid_url
except ImportError:
    from goal_anchors import LIMITS
    from fixture_identity import parse_time
    from metrics_ledger import normalize_score
    from research_data import odds, valid_url


def low_zero(price):
    value = odds(price)
    return value < LIMITS['0'] if value is not None else None


def zero_counts():
    return {band: {'n': 0, 'under_2_5': 0, 'nil_nil': 0}
            for band in ('<11', '>=11', '=9', '=10.5')}


def count_zero(groups, price, actual):
    price, score = odds(price), normalize_score(actual)
    if price is None or not score:
        return
    goals = sum(map(int, score.split('-')))
    labels = ['<11' if low_zero(price) else '>=11']
    if price in (9, 10.5):
        labels.append(f'={price:g}')
    for label in labels:
        group = groups[label]
        group['n'] += 1
        group['under_2_5'] += goals <= 2
        group['nil_nil'] += goals == 0


def verified_venue_rows(form, cutoff):
    """Return one uncontested, same-venue observation per kickoff within 30 days."""
    until = parse_time(cutoff)
    out = {}
    for side in ('home', 'away'):
        records = (form.get(side) or {}).get('matches') or []
        unique, conflicts = {}, set()
        for r in records:
            if not isinstance(r, dict) or r.get('venue_side') != side:
                continue
            when, captured = parse_time(r.get('kickoff_at')), parse_time(r.get('captured_at'))
            gf, ga = r.get('goals_for'), r.get('goals_against')
            if (not until or not when or not captured or when < until - timedelta(days=30)
                    or not when + timedelta(minutes=90) <= captured <= until
                    or not valid_url(r.get('source_url')) or not r.get('source') or not r.get('fixture_id')
                    or any(type(g) is not int or g < 0 for g in (gf, ga))):
                continue
            # A team cannot play two fixtures at the same kickoff. Collapse feeds;
            # do not pool conflicting results or double-count one performance.
            record = (gf, ga, r.get('competition') or 'unknown')
            if when in unique and unique[when] != record:
                conflicts.add(when)
            unique[when] = record
        out[side] = [r for k,r in unique.items() if k not in conflicts]
    return out


def one_one_evidence(form, cutoff):
    """Count matches, not goals: one cup rout must never represent several matches."""
    out = {}
    for side, rows in verified_venue_rows(form, cutoff).items():
        def counts(items):
            return {'n': len(items), 'scored': sum(gf > 0 for gf, _, _ in items),
                    'conceded': sum(ga > 0 for _, ga, _ in items)}
        out[side] = {**counts(rows), 'by_competition': {
            comp: counts([r for r in rows if r[2] == comp]) for comp in sorted({r[2] for r in rows})}}
    return out


def goal_evidence(rows, score):
    """Separate the two samples: scoring and opposing concessions are not votes."""
    support = {}
    for side, opponent, target in zip(('home', 'away'), ('away', 'home'), map(int, score.split('-'))):
        def tally(games, index):
            if not games:
                return None
            return {'hits': sum(v[index] >= target if target else v[index] == 0 for v in games),
                    'n': len(games)}
        support[side] = {'goals': target, 'condition': 'at_least' if target else 'exact_zero',
                         'scored': tally(rows[side], 0), 'opponent_conceded': tally(rows[opponent], 1)}
    return support


def scoring_paths(samples):
    checks = {}
    for side, opponent in (('home', 'away'), ('away', 'home')):
        attack, defence = samples.get(side) or {}, samples.get(opponent) or {}
        if not attack.get('n') or not defence.get('n'):
            checks[side] = 'missing_sample'
        elif attack.get('scored', 0) and defence.get('conceded', 0):
            checks[side] = 'observed_in_both_samples'
        else:
            checks[side] = 'no_support_in_one_or_both_samples'
    return checks


def count_one_one(groups, row, locked, actual):
    pred = row.get('prediction') or {}
    if normalize_score(pred.get('predicted_score')) != '1-1':
        return
    end = min(parse_time(pred.get('analysis_cutoff')) or locked, locked)
    form = pred.get('recent_form') or row.get('recent_form') or {}
    checks = set(scoring_paths(one_one_evidence(form, end)).values())
    group = ('missing_sample' if 'missing_sample' in checks else
             'unconfirmed' if 'no_support_in_one_or_both_samples' in checks else 'both_observed')
    counts = groups.setdefault(group, dict.fromkeys(('n','exact','both_scored','nil_nil'), 0))
    counts['n'] += 1
    counts['exact'] += actual == '1-1'
    counts['both_scored'] += all(map(int, actual.split('-')))
    counts['nil_nil'] += actual == '0-0'


def matrix_to_draw(case):
    """Isolate the matrix decision *before* any later secondary-score promotion."""
    before = case.get('secondary_review') or {}
    method = before.get('baseline_selection', case.get('selection'))
    gpt = normalize_score(case.get('gpt'))
    matrix = normalize_score(before.get('baseline', case.get('primary')))
    if method not in ('matrix_mode', 'reviewed_challenger') or not gpt or not matrix:
        return None
    if _direction(gpt) != 0 and _direction(matrix) == 0:
        return {'gpt': gpt, 'matrix': matrix, 'selection': method}
    return None


def _direction(score):
    h, a = map(int, score.split('-'))
    return (h > a) - (h < a)


def rewrite_counts():
    return dict.fromkeys(('n', 'direction_gained', 'direction_lost', 'direction_neither',
                          'exact_gained', 'exact_lost'), 0)


def count_rewrite(counts, change, actual):
    if change and (score := normalize_score(actual)):
        picked, original = change['matrix'], change['gpt']
        settled = _direction(score)
        counts['n'] += 1
        counts['direction_gained'] += settled == 0
        counts['direction_lost'] += settled == _direction(original)
        counts['direction_neither'] += settled not in (0, _direction(original))
        counts['exact_gained'] += picked == score
        counts['exact_lost'] += original == score
