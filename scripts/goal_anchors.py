"""Four total-goal prices from one curve. They are not independent votes."""
try:
    from .research_data import odds
    from .metrics_ledger import normalize_score
except ImportError:
    from research_data import odds
    from metrics_ledger import normalize_score


LIMITS = {'0': 11, '4': 5.25, '6': 13, '7+': 23}


def classify(totals):
    prices = {band: odds(totals.get(band)) for band in LIMITS}
    flags = {band: price < LIMITS[band] if price is not None else None
             for band, price in prices.items()}
    active = [band for band, flag in flags.items() if flag]
    missing = [band for band, flag in flags.items() if flag is None]
    # Partial quotes may support an individual check, never a negative control.
    combination = None if missing else ('/'.join(active) or 'none')
    return {'limits': dict(LIMITS), 'prices': prices, 'flags': flags,
            'missing': missing, 'combination': combination}


def summarize_anchors(samples):
    """Use a common denominator: one complete prematch curve and one regulation score."""
    pairs = {band: {side: {'n': 0, 'exact': 0, 'range': 0} for side in ('on', 'off')}
             for band in LIMITS}
    groups = {}
    for totals, actual in samples:
        score = normalize_score(actual)
        if not score or any(odds(totals.get(k)) is None for k in ('0','1','2','3','4','5','6','7+')):
            continue
        audit = classify(totals)
        if audit['missing']:
            continue
        goals = sum(map(int, score.split('-')))
        actual_band = str(goals) if goals < 7 else '7+'
        ranges = {'0': goals <= 2, '4': goals >= 4, '6': goals >= 6, '7+': goals >= 7}
        group = groups.setdefault(audit['combination'], dict.fromkeys(
            ('n', 'zero', 'under_2_5', 'four_plus', 'six_plus', 'seven_plus'), 0))
        group['n'] += 1
        group['zero'] += goals == 0
        for band, field in (('0', 'under_2_5'), ('4', 'four_plus'), ('6', 'six_plus'), ('7+', 'seven_plus')):
            group[field] += ranges[band]
            arm = pairs[band]['on' if audit['flags'][band] else 'off']
            arm['n'] += 1
            arm['exact'] += actual_band == band
            arm['range'] += ranges[band]
    return {'n': sum(row['n'] for row in groups.values()), 'bands': pairs, 'combinations': groups}
