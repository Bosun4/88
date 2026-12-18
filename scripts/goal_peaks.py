"""Exact-goal price bands and conditional adjacent totals. No fixture probabilities."""
from decimal import Decimal
from math import sqrt

from scripts.research_data import odds


LABELS = ('0', '1', '2', '3', '4', '5', '6', '7+')
# Widths in hundredths, fixed before selecting any candidate. With 0.05 ticks
# the 4-goal intervals ending at 5.25, 5.15, ... each cover two quotes.
WIDTH = (50, 20, 10, 10, 10, 25, 50, 100)


def lower(hits, n):
    # Rank only, not a post-selection confidence claim.
    return (hits + 1.9208 - 1.96 * sqrt(hits*(n-hits)/n + .9604)) / (n + 3.8416)


def cents(prices):
    result = []
    for key in LABELS:
        value = odds(prices.get(key))
        if value is None:
            return None
        scaled = Decimal(str(value)) * 100
        if scaled != int(scaled):
            return None  # do not silently round a price onto the other side of a cut
        result.append(int(scaled))
    return tuple(result)


def tally(rows, i):
    # Keep the entire denominator: the match need not end in either adjacent bin.
    return {'n': len(rows), 'below': sum(g < i for _, _, g in rows),
            'same': sum(g == i for _, _, g in rows), 'next': sum(g == i+1 for _, _, g in rows),
            'above': sum(g > i+1 for _, _, g in rows)}


def partition(rows, select):
    group, rest = [], []
    for r in rows:
        (group if select(r[1]) else rest).append(r)
    return group, rest


def check(group, rest, i, edge, train):
    target = i + int(edge)
    hits = [d for d, _, g in group if g == target]
    other = sum(g == target for _, _, g in rest)
    minimum = (8 if edge else 6) if train else 5
    if len(group) < minimum or len(rest) < (8 if train else 5):
        return 'sparse'
    if len(set(hits)) < 2:
        return 'few_hits'
    if len(hits)*len(rest) <= other*len(group):
        return 'no_lift'
    if edge and len(hits) <= sum(g == i for _, _, g in group):
        return 'no_crossover'
    return 'supported'


def choose(early, late, i, cuts, selector, edge=False):
    # The later days never participate in selecting the price or breaking ties.
    best = None
    for cut in sorted(cuts):
        group, rest = partition(early, selector(cut))
        if check(group, rest, i, edge, True) != 'supported':
            continue
        n = len(group)
        score = lower(sum(g == i + int(edge) for _, _, g in group), n)
        if best is None or (score, n) > best[:2]:
            best = score, n, cut, group, rest
    if best is None:
        return None
    _, _, cut, group, rest = best
    test, control = partition(late, selector(cut))
    return {'cut': cut / 100, 'train': tally(group, i), 'other': tally(rest, i),
            'test': tally(test, i), 'control': tally(control, i),
            'status': check(test, control, i, edge, False)}


def peak_model(sample, bands):
    rows = [(day, values, min(goals, 7)) for day, prices, goals in sample
            if (values := cents(prices)) is not None]
    days = sorted({d for d, _, _ in rows})
    if len(days) < 5:
        return {}
    split = days[int(len(days)*.7)]
    train = [r for r in rows if r[0] < split]
    test = [r for r in rows if r[0] >= split]
    peaks, links = {}, {}
    for i, name in enumerate(LABELS):
        width = WIDTH[i]
        cap = int(100 * bands[name][0]) if name in bands else None
        early = [r for r in train if cap is None or r[1][i] <= cap]
        late = [r for r in test if cap is None or r[1][i] <= cap]
        cuts = {p[i] + ((cap or 0)-p[i]) % width for _, p, _ in early}
        peak = choose(early, late, i, cuts, lambda end: lambda p: end-width < p[i] <= end)
        peaks[name] = peak
        if peak:
            peak['over'] = (round(peak['cut']*100) - width)/100
            in_band = [r for r in early + late if peak['over'] < r[1][i]/100 <= peak['cut']]
            peak['at_price'] = {f'{p/100:.2f}': tally([r for r in in_band if r[1][i] == p], i)
                                for p in sorted({r[1][i] for r in in_band})}
            peak['within'] = tally([r for r in early + late if r[1][i]/100 <= peak['cut']], i)
        if i == 7:
            break
        links[name] = None
        if not peak:
            continue
        high = round(peak['cut'] * 100)
        low = high - width
        # For 0,1,2, a more expensive current bin is the higher-goals side.
        # For 3 and above, explicitly test the user's tighter-price hypothesis.
        def past(p):
            return p[i] > high if i < 3 else p[i] <= low
        source = [r for r in train if past(r[1])]
        recent = [r for r in test if past(r[1])]
        candidate = choose(source, recent, i, {p[i+1] for _, p, _ in source},
                           lambda limit: lambda p: p[i+1] <= limit, edge=True)
        links[name] = {'side': 'above' if i < 3 else 'below', 'boundary': (high if i < 3 else low)/100,
                       'pool': tally(source + recent, i), 'candidate': candidate}
    return {'split': str(split), 'n': len(rows), 'peaks': peaks, 'links': links}


def curve(prices):
    values = cents(prices)
    if not values:
        return {}
    raw = [100 / p for p in values]
    weights = [v / sum(raw) for v in raw]
    centre = sum(i*w for i, w in enumerate(weights))
    slopes = [b-a for a, b in zip(weights, weights[1:])]
    return {'mass': [round(w, 9) for w in weights],
            'mode': values.index(min(values)),
            'median': next(i for i in range(8) if sum(weights[:i+1]) >= .5),
            'centre': round(centre, 6),
            'spread': round(sqrt(sum(w*(i-centre)**2 for i, w in enumerate(weights))), 6),
            'slope': [round(x, 6) for x in slopes],
            'curvature': [round(b-a, 6) for a, b in zip(slopes, slopes[1:])]}


def signals(model, prices):
    """Apply two same-snapshot conditions. A link cannot trigger another link."""
    current = cents(prices)
    if not model or current is None:
        return {}
    peak_hits, crossings = [], []
    for i, name in enumerate(LABELS):
        peak = model['peaks'].get(name)
        if not peak or peak['status'] != 'supported':
            continue
        quote = current[i]/100
        if peak['over'] < quote <= peak['cut']:
            peak_hits.append(name)
        link = model['links'].get(name)
        if not link or not link['candidate'] or link['candidate']['status'] != 'supported':
            continue
        past = (quote > link['boundary'] if link['side'] == 'above' else quote <= link['boundary'])
        if past and current[i+1]/100 <= link['candidate']['cut']:
            crossings.append({'from': name, 'to': LABELS[i+1]})
    return {**model, 'peak_hits': peak_hits, 'crossings': crossings}
