"""Price strata and one independently settled, directly quoted score per fixture."""
from decimal import Decimal
from math import exp, fsum, lgamma, log

try:
    from .fixture_identity import kickoff_time, parse_time
    from .goal_anchors import LIMITS
    from .metrics_ledger import normalize_score
    from .research_data import odds, valid_url, handicap_value
except ImportError:
    from fixture_identity import kickoff_time, parse_time
    from goal_anchors import LIMITS
    from metrics_ledger import normalize_score
    from research_data import odds, valid_url, handicap_value


VERSION = 'price-balance-v1'
THRESHOLDS = {**LIMITS, '5': 10}
WINDOWS = {'0': (8.5, 9.5), '4': (4.1, 4.5), '5': (8.25, 9.25)}
MARKS = ('0', '1', '2', '3', '4', '5', '6', '7+')
ROUTES = ('low', 'four', 'five_six')
SCORE_GROUPS = {'low': ('0-0', '1-0', '1-1'), 'four': ('2-2', '3-1', '4-0'),
                'five_six': ('3-2', '4-1', '5-0', '4-2', '3-3')}
GROUPS = tuple(key for keys in SCORE_GROUPS.values() for key in keys)


def score_group(score):
    """Only home/away mirror images share promotion evidence."""
    return '-'.join(sorted(score.split('-'), key=int, reverse=True))


def profile(totals):
    prices = {key: odds(totals.get(key)) for key in MARKS}
    flags = {key: prices[key] < limit if prices[key] is not None else None
             for key, limit in THRESHOLDS.items()}
    zones = {}
    for key, (lower, upper) in WINDOWS.items():
        price = prices[key]
        zones[key] = (None if price is None else 'off' if not flags[key] else
                      'below' if price < lower else 'near' if price <= upper else 'above')
    tail = prices['7+']
    return {'flags': flags, 'zones': zones, 'windows': WINDOWS, 'five': prices['5'],
            'seven': tail, 'tail': None if tail is None else 'lt13' if tail < 13 else '13to23' if tail < 23 else 'ge23',
            'complete': all(price is not None for price in prices.values())}


def strength(result):
    home, draw, away = (odds(result.get(key)) for key in ('home', 'draw', 'away'))
    if not all((home, draw, away)) or draw <= min(home, away):
        return 'unknown'
    if Decimal(str(max(home, away))) <= Decimal('1.5') * Decimal(str(min(home, away))):
        return 'balanced'
    return 'favorite' if min(home, away) <= 1.6 else 'moderate'


def goal_count(score):
    return sum(map(int, score.split('-')))


def propose(quotes, primary, samples=None, league_stats=None):
    """Choose one price-supported comparison, ignoring all outcomes and future feedback."""
    totals = quotes.get('total_goals') or {}
    result = quotes.get('result') or {}
    prices = quotes.get('correct_score') or {}
    signals = profile(totals)
    flags = signals['flags']
    shape = strength(result)
    primary = normalize_score(primary)
    if not signals['complete'] or shape == 'unknown' or not primary:
        return None
    if flags['0'] and any(flags[key] for key in ('4', '5', '6', '7+')):
        return None
    home_favored = odds(result['home']) < odds(result['away'])
    tied = odds(result['home']) == odds(result['away'])
    def orient(score):
        return score if home_favored else '-'.join(reversed(score.split('-')))
    venue = samples or {}
    sides = [venue.get(side) or {} for side in ('home', 'away')]
    both = all(side.get('n', 0) >= 2 and side.get('scored', 0) and side.get('conceded', 0) for side in sides)
    weak = sides[1 if home_favored else 0]
    blank = not tied and weak.get('n', 0) >= 2 and weak.get('scored') == 0
    local = league_stats or {}
    enough = local.get('n', 0) >= 10
    high_league = enough and local.get('four_plus', 0) * 2 >= local['n']
    low_league = enough and local.get('small', 0) * 2 >= local['n']
    extend_margin = primary in ('2-1', '1-2') and not blank and not tied
    deep_tail = flags['6'] and signals['tail'] == 'lt13'
    middle_tail = flags['6'] and signals['tail'] == '13to23' and extend_margin
    five_window = signals['zones']['5'] == 'near' and (flags['7+'] or (flags['4'] and high_league))
    if flags['0']:
        route = 'low'
        compact = odds(totals['1']) <= 5 and odds(totals['2']) <= 3.5
        options = ['1-1', '0-0'] if both else ['0-0', '1-1']
        if not compact and not low_league and not tied and signals['zones']['0'] == 'above':
            options.insert(0, orient('1-0'))
        reason = '零球低于11，检查零封与双方得分。' + ('双方同场地有进失球记录。' if both else '双方破门依据不足。')
    elif flags['5'] and (deep_tail or middle_tail or five_window):
        route = 'five_six'
        options = ['4-1', '5-0', '4-2'] if shape == 'favorite' else ['3-2', '3-3', '4-2']
        if blank:
            options.insert(0, '5-0')
        options = [orient(score) for score in options]
        if extend_margin:
            options.insert(0, '3-2' if primary == '2-1' else '2-3')
        if not flags['6']:
            options = [score for score in options if goal_count(score) == 5]
        if tied:
            options = ['3-3'] if flags['6'] else []
        elif shape == 'balanced' and both and deep_tail:
            options.insert(0, '3-3')
        if deep_tail:
            reason = '5球低于10、6球低于13，7+低于13，比较双方互攻与单方多进球。'
        elif middle_tail:
            reason = '5球低于10、6球低于13，7+在13至不足23，检查相同净胜球的高比分。'
        else:
            reason = '5球在8.75附近，' + ('7+低于23。' if flags['7+'] else '4球低于5.25且本联赛至少半数达到4球。')
    elif flags['4'] and (signals['zones']['4'] == 'near' or flags['6'] and flags['7+'] or high_league):
        route = 'four'
        if shape == 'balanced':
            options = ['2-2']
        elif shape == 'favorite' and blank:
            options = ['4-0', '3-1']
        else:
            options = ['3-1', '4-0'] if shape == 'favorite' else ['2-2', '3-1']
        options = [orient(score) for score in options]
        reason = '4球低于5.25，比较均势互攻与单方多进球。'
    else:
        return None
    for score in dict.fromkeys(options):
        if score == primary:
            continue
        price = odds(prices.get(score))
        if price is not None:
            return {'route': route, 'score': score, 'quoted_odds': price, 'shape': shape,
                    'group': score_group(score),
                    'total_odds': odds(totals[str(goal_count(score))]), 'reason': reason}
    return None


def ranked_scores(items):
    scores = [normalize_score(item.get('score') if isinstance(item, dict) else item)
              for item in (items or [])[:3]]
    return list(dict.fromkeys(score for score in scores if score))


def rerank(before, candidate):
    if not candidate or not before or candidate['score'] in before or len(before) < 2:
        return before
    return before[:-1] + [candidate['score']]


def empty_results(keys=ROUTES):
    fields = ('samples', 'gained', 'lost', 'direction_gained', 'direction_lost',
              'coverage_gained', 'coverage_lost', 'promoted', 'promotion_gained', 'promotion_lost')
    return {key: dict.fromkeys(fields, 0) for key in keys}


def count_result(results, audit, actual, by_score=None):
    actual = normalize_score(actual)
    if audit.get('version') != VERSION or not actual:
        return
    candidate = audit.get('candidate') or {}
    score = normalize_score(candidate.get('score'))
    baseline = normalize_score(audit.get('baseline'))
    before = audit.get('before') or []
    after = audit.get('after') or []
    route = candidate.get('route')
    if (not baseline or not score or baseline == score or score_group(score) not in SCORE_GROUPS.get(route, ())
            or not before or before[0] != baseline or len(before) != len(after)
            or len(before) < 2 or ranked_scores(before) != before or ranked_scores(after) != after):
        return
    def direction(value):
        home, away = map(int, value.split('-'))
        return (home > away) - (home < away)
    observed = direction(actual)
    groups = [results[route]]
    if by_score is not None:
        groups.append(by_score[score_group(score)])
    for group in groups:
        group['samples'] += 1
        group['gained'] += score == actual
        group['lost'] += baseline == actual
        group['direction_gained'] += direction(score) == observed != direction(baseline)
        group['direction_lost'] += direction(baseline) == observed != direction(score)
        group['coverage_gained'] += actual in after and actual not in before
        group['coverage_lost'] += actual in before and actual not in after
        if audit.get('promoted'):
            group['promoted'] += 1
            group['promotion_gained'] += score == actual
            group['promotion_lost'] += baseline == actual


def valid_snapshot(match, cutoff):
    captured = parse_time(match.get('captured_at'))
    kickoff = kickoff_time(match)
    quoted = parse_time(match.get('quoted_at')) if match.get('quoted_at') else captured
    return bool(cutoff and kickoff and captured and quoted and quoted <= captured <= cutoff < kickoff
                and match.get('source') and valid_url(match.get('source_url')))


def price_groups(samples):
    groups = {}
    for totals, score in samples:
        signals = profile(totals)
        score = normalize_score(score)
        if not signals['complete'] or not score:
            continue
        goals = goal_count(score)
        groups_for_row = {**signals['zones'], '6': 'on' if signals['flags']['6'] else 'off', '7+': signals['tail']}
        for band, zone in groups_for_row.items():
            counts = groups.setdefault(band, {}).setdefault(zone, dict.fromkeys(
                ('n', 'exact', 'small', 'four_plus', 'five_plus', 'five_six', 'seven_plus'), 0))
            counts['n'] += 1
            counts['exact'] += goals >= 7 if band == '7+' else goals == int(band)
            counts['small'] += goals <= 2
            counts['four_plus'] += goals >= 4
            counts['five_plus'] += goals >= 5
            counts['five_six'] += goals in (5, 6)
            counts['seven_plus'] += goals >= 7
    return groups


def handicap_comparison(quotes, line, primary, samples):
    # A missing three-way market is not a reason to discard a complete handicap.
    # These scenarios never borrow the full-market promotion history.
    line = handicap_value(line)
    handicap = quotes.get('handicap') or {}
    totals = quotes.get('total_goals') or {}
    signals = profile(totals)
    flags = signals['flags']
    if (all(odds((quotes.get('result') or {}).get(k)) for k in ('home', 'draw', 'away'))
            or line is None or abs(line) < 2 or not signals['complete'] or flags['0']
            or not (flags['4'] and flags['5'] and flags['6'] and signals['tail'] == 'lt13')
            or not all(odds(handicap.get(k)) for k in ('home_cover', 'draw', 'away_cover'))):
        return None
    underdog = (samples or {}).get('away' if line < 0 else 'home') or {}
    paths = []
    for strong, weak in ((5, 0), (4, 1), (5, 1), (4, 2)):
        home, away = (strong, weak) if line < 0 else (weak, strong)
        score = f'{home}-{away}'
        exact = odds((quotes.get('correct_score') or {}).get(score))
        if not exact or score == primary:
            continue
        result = 'draw' if home+line == away else 'home_cover' if home+line > away else 'away_cover'
        paths.append({'score': score, 'quoted_odds': exact, 'total_odds': odds(totals[str(home+away)]),
                      'handicap': result, 'handicap_odds': odds(handicap[result]), 'shutout': weak == 0})
    if not paths:
        return None
    return {'line': line, 'paths': paths, 'underdog_n': underdog.get('n', 0),
            'underdog_scored': underdog.get('scored') if underdog.get('n') else None,
            'reason': '普通胜平负缺报，按深让和总进球核对零封与受让方破门，保留原排名。'}


def make_audit(pred, quotes, match):
    case = pred.get('score_scenarios') or {}
    cutoff = parse_time(pred.get('analysis_cutoff'))
    baseline = normalize_score(pred.get('predicted_score'))
    before = ranked_scores(pred.get('top3'))
    if (pred.get('is_abstain') or not baseline or len(before) < 2 or before[0] != baseline
            or len(before) != len(pred.get('top3') or [])
            or not valid_snapshot(match, cutoff) or case.get('policy') != 'joint-refine-v30'):
        return None
    context = (pred.get('linked_markets') or {}).get('previous_league_quotes') or {}
    local = None
    if (context.get('league') == match.get('league') and context.get('source') == match.get('source')
            and (stamp := parse_time(context.get('as_of'))) and stamp <= cutoff):
        local = (context.get('league_review') or {}).get('local')
    samples = (pred.get('score_comparison') or {}).get('one_one_evidence')
    candidate = propose(quotes, baseline, samples, local)
    trial = rerank(before, candidate)
    after = trial if candidate and candidate['score'] == '0-0' else before
    return {'version': VERSION, 'candidate': candidate, 'baseline': baseline, 'before': before,
            'trial': trial, 'after': after, 'promoted': False}


def can_promote(counts):
    if not isinstance(counts, dict):
        return False
    keys = ('samples', 'gained', 'lost', 'direction_gained', 'direction_lost')
    if not all(type(counts.get(key)) is int and 0 <= counts[key] <= 1000000 for key in keys):
        return False
    wins, losses = counts['gained'], counts['lost']
    paired = wins + losses
    if (counts['samples'] < 30 or paired > counts['samples'] or wins <= losses
            or counts['direction_gained'] < counts['direction_lost']
            or counts['direction_gained'] + counts['direction_lost'] > counts['samples']):
        return False
    chance = fsum(exp(lgamma(paired + 1) - lgamma(index + 1) - lgamma(paired - index + 1)
                      - paired * log(2)) for index in range(losses + 1))
    return chance <= 0.05 / len(GROUPS)


def published_audit(pred, match, locked, quotes):
    """Only the frozen, actually published decision can contribute to feedback."""
    case = pred.get('score_scenarios') or {}
    audit = case.get('price_balance') or {}
    cutoff = parse_time(pred.get('analysis_cutoff'))
    before = audit.get('before') or []
    primary = normalize_score(pred.get('predicted_score'))
    if (audit.get('version') != VERSION or not locked or not cutoff or cutoff > locked
            or not before or audit.get('baseline') != before[0] or not primary
            or primary != case.get('primary') or audit.get('after') != ranked_scores(pred.get('top3'))
            or len(before) != len(pred.get('top3') or [])):
        return None
    # The comparison is deterministically reproducible from the pre-decision ranking.
    saved = make_audit({**pred, 'predicted_score': before[0], 'top3': before}, quotes, match)
    if not saved or audit.get('candidate') != saved['candidate'] or audit.get('trial') != saved['trial']:
        return None
    expected = saved['after']
    if audit.get('promoted'):
        if not saved['candidate'] or case.get('selection') != 'price_balance':
            return None
        score = saved['candidate']['score']
        expected = ([score] + [item for item in before if item != score])[:len(before)]
    return audit if expected == audit['after'] and expected[0] == primary else None


def apply_balance(pred, quotes, match, *, audit_only=False):
    case = pred.get('score_scenarios') or {}
    if 'price_balance' in case:
        return
    audit = make_audit(pred, quotes, match)
    if not audit:
        return
    case['price_balance'] = audit
    candidate = audit['candidate']
    if not candidate:
        evidence = (pred.get('score_comparison') or {}).get('one_one_evidence')
        comparison = handicap_comparison(quotes, (pred.get('linked_markets') or {}).get('home_handicap'),
                                          audit['baseline'], evidence)
        if comparison:
            case['handicap_comparison'] = comparison
        return
    feedback = match.get('forward_score_review') or {}
    report = feedback.get('balance_settlement') or {}
    as_of = parse_time(feedback.get('as_of'))
    if (feedback.get('scope') == 'strict_forward' and feedback.get('policy') == case['policy']
            and report.get('version') == VERSION and as_of and as_of <= parse_time(pred['analysis_cutoff'])):
        audit['history'] = (report.get('by_score') or {}).get(candidate['group']) or {}
        audit['history_as_of'] = feedback['as_of']
    if audit_only:
        audit.update(after=audit['before'], comparison_only=True)
        return
    if (candidate['score'] != (case.get('matrix_veto') or {}).get('score')
            and can_promote(audit.get('history') or {})
            and not (case.get('secondary_review') or {}).get('selected_method')):
        from scripts.secondary_score import promote_score
        promote_score(pred, case, audit, candidate, 'price_balance')
        audit['promoted'] = True
        pred['top3'] = pred['top3'][:len(audit['before'])]
        audit['after'] = ranked_scores(pred['top3'])
    elif audit['after'] != audit['before']:
        pred['top3'] = pred['top3'][:len(audit['after']) - 1] + [
            {'score': candidate['score'], 'prob': None, 'logic': candidate['reason']}]
