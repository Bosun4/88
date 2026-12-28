"""Describe public preferences and pricing differences; no stake, tip or outcome input."""
from math import isfinite
from statistics import median

from scripts.fixture_identity import parse_time, kickoff_time
from scripts.research_data import odds, valid_url, handicap_value

SIDES = ('home', 'draw', 'away')


def weights(prices):
    if not isinstance(prices, dict):
        return None
    values = [odds(prices.get(k)) for k in SIDES]
    if not all(values):
        return None
    total = sum(1 / x for x in values)
    return {k: 1 / v / total for k, v in zip(SIDES, values)}


def public_view(row, local):
    votes = row.get('vote')
    if not local or not isinstance(votes, dict) or row.get('source') != 'wencai':
        return None
    try:
        values = [float(str(votes.get(k))) for k in ('win', 'same', 'lose')]
    except (ValueError, TypeError):
        return None
    if not (99 <= sum(values) <= 101 and all(0 <= n <= 100 for n in values)):
        return None
    gaps = {k: round(v - local[k]*100, 2) for k, v in zip(SIDES, values)}
    return dict(vote_pct=dict(zip(SIDES, values)), gap_pp=gaps,
                tracks_price=max(map(abs, gaps.values())) <= 1)


def paired_lines(international):
    """One valid, recent spread and total per bookmaker, never cross companies."""
    books = {}
    for q in international.get('quotes') or []:
        kind, name, line = q.get('market'), q.get('bookmaker'), q.get('point')
        if (kind not in ('spreads', 'totals') or not isinstance(name, str) or not name.strip()
                or type(line) not in (float, int) or not isfinite(line) or line*4 % 1
                or (kind == 'totals' and line <= 0)):
            continue
        keys = ('home', 'away') if kind == 'spreads' else ('over', 'under')
        prices = q.get('prices')
        if not isinstance(prices, dict) or not all(odds(prices.get(k)) for k in keys):
            continue
        group = books.setdefault(name, {})
        group[kind] = None if kind in group else dict(point=line, last_update=q['last_update'],
                                                       **{k: odds(prices[k]) for k in keys})
    return [dict(book=name, **group) for name, group in sorted(books.items())
            if group.get('totals') and group.get('spreads')]


def market_lens(row, quotes):
    """row has passed sourced_evidence, including provider/fixture/time validation."""
    end, start, capture = parse_time(row.get('analysis_cutoff')), kickoff_time(row), parse_time(row.get('captured_at'))
    if not (capture and end and start and capture <= end < start and valid_url(row.get('source_url'))):
        return {}
    local = weights(quotes['result'])
    intl = row.get('international_lines') or {}
    titan = row.get('titan_1x2') or {}
    # Pick a single external source; overlapping feeds are not independent votes.
    consensus = None
    for source, items in [(intl, [(q.get('bookmaker'), q.get('prices')) for q in intl.get('quotes', [])
                                 if q.get('market') == 'h2h']),
                          (titan, [(q.get('bookmaker'), q) for q in titan.get('quotes', [])])]:
        books = {}
        for book, prices in items:
            if isinstance(book, str) and book.strip() and (w := weights(prices)):
                key = book.strip().casefold()
                books[key] = None if key in books else w
        unique = [w for w in books.values() if w]
        if len(unique) < 2:
            continue
        w = {k: median(x[k] for x in unique) for k in SIDES}
        mass = sum(w.values())
        consensus = dict(source=source['source'], captured_at=source['captured_at'], books=len(unique),
                         reference_pct={k: round(100*v/mass, 2) for k, v in w.items()},
                         kelly_index={k: round(odds(quotes['result'][k])*v/mass, 4)
                                      for k, v in w.items()} if local else None)
        break
    line = handicap_value(row.get('give_ball'))
    # No provider update time: keep the snapshot out of the fresh-line decision gate.
    observation = row.get('espn_lines')
    return dict(**({'observed_book': observation} if observation else {}), home_handicap=line, depth=None if line is None else 'deep' if abs(line) >= 2 else 'shallow',
                public=public_view(row, local), external=consensus, asian=paired_lines(intl),
                meaning='投票减本地报价归一占比，单位百分点。tracks_price 表示三项偏差均不超过1个百分点，不能当作独立热度证据。凯利相对指数=本地报价×外部多公司归一中位份额；非真实胜率、资金量、投注比例或诱盘证明。')
