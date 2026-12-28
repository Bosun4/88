"""v37. Price screens, signed margins and structured dissent. No fixture outcomes here."""
from .goal_peaks import curve
from .linked_markets import score_path
from .metrics_ledger import normalize_score
from .research_data import handicap_value, odds
from .score_balance import profile
from .secondary_score import outcome

ROLES = ('market_history', 'context_risk')


def split_score(total, margin):
    """Return the only feasible regulation score, or None for incompatible inputs."""
    if (type(total) is not int or type(margin) is not int or total < abs(margin)
            or (total + margin) % 2):
        return None
    return f'{(total + margin)//2}-{(total - margin)//2}'


def difference(score):
    h, a = map(int, score.split('-'))
    return h - a


def screen(totals):
    p = profile(totals)
    if not p['complete']:
        return None
    f = p['flags']
    if f['4'] and f['5']:
        return 'linked' if f['6'] and f['7+'] else 'near'
    return 'other'


def interval(score):
    n = sum(map(int, score.split('-')))
    return '0-2' if n <= 2 else '3-4' if n <= 4 else '5+'


def price_range(mass):
    """Aggregate the whole price curve before considering any exact score."""
    weights = {'0-2': sum(mass[:3]), '3-4': sum(mass[3:5]), '5+': sum(mass[5:])}
    ordered = sorted(weights, key=weights.get, reverse=True)
    lead = weights[ordered[0]] - weights[ordered[1]]
    return dict(label=ordered[0] if lead > 1e-8 else None, runner_up=ordered[1],
                gap_pp=round(100*lead, 2), weights={k:round(v, 5) for k,v in weights.items()})


def goal_pressure(totals, lines):
    """One price curve, never four independent signals or a forecast probability."""
    shape = curve(totals)
    ctx = lines.get('context') or {}
    if not ctx.get('source') or not shape:
        return {'status': 'incomplete'}
    band = screen(totals)
    m = shape['mass']
    return dict(status='ready', band=band, zero=profile(totals)['flags']['0'],
                goal_range=price_range(m),
                prices={k: odds(totals[k]) for k in ('0', '3', '4', '5', '6', '7+')},
                weight_4_plus=round(sum(m[4:]), 5), weight_6_plus=round(sum(m[6:]), 5),
                history=(lines.get('pressure_history') or {}).get(band),
                gaps=[g for g in ctx.get('gaps', []) if 'conflict' in g or 'venue_unknown' in g])


def margin_check(entry, analysts):
    """Bounded referee-only stress table. A bucket's price never becomes an exact price."""
    first = {role: s for role in ROLES if isinstance(analysts.get(role), dict) and
             (s := normalize_score(analysts[role].get('predicted_score')))}
    result = dict(first=first, direction_split=len(set(map(outcome, first.values()))) > 1,
                  examples=[], status='incomplete')
    q = entry.get('market_quotes') or {}
    pressure = entry.get('goal_pressure') or {}
    handicap = entry.get('handicap') or {}
    line = handicap_value(handicap.get('home_goal_adjustment') if isinstance(handicap, dict) else handicap)
    if not first or pressure.get('status') != 'ready' or line is None or not q.get('correct_score'):
        return result
    markets = {k: q.get(k) or {} for k in ('total_goals', 'handicap', 'result', 'correct_score')}
    margins = {}
    def add(margin, source):
        if abs(margin) <= 7:
            margins.setdefault(margin, []).append(source)
    for role, s in first.items():
        add(difference(s), role)
    add(-line, 'handicap_draw')
    # Keep the strongest alternate direction in view, including a risk-only margin.
    four_goal_paths = {}
    for role, s in first.items():
        items = [x for field in ('top3', 'risk_score_candidates')
                 if isinstance(analysts[role].get(field), list) for x in analysts[role][field][:3]]
        reverse = False
        for item in items:
            if not isinstance(item, dict) or not str(item.get('logic') or item.get('reason') or '').strip():
                continue
            alt = normalize_score(item.get('score'))
            if not alt:
                continue
            if not reverse and difference(alt) * difference(s) < 0:
                add(difference(alt), role + '_reverse')
                reverse = True
            if sum(map(int, alt.split('-'))) == 4 and odds(markets['correct_score'].get(alt)):
                four_goal_paths.setdefault(difference(alt), []).append(role + ':' + alt)
    if pressure['zero']:
        add(0, 'low')
    high = pressure['band'] in ('linked', 'near')
    teams = (entry.get('adaptive_lines') or {}).get('context', {}).get('teams') or {}
    from .score_transition import side_paths
    def example(total, margin, sources, *, direct=False):
        s = split_score(total, margin)
        if not s or len(result['examples']) >= 18 or any(r['score'] == s for r in result['examples']):
            return
        path = score_path(s, markets, line)
        if direct and not (odds(path['score_odds']) and odds(path['total_odds'])):
            return
        sample = (side_paths(teams, s) if all((teams.get(k) or {}).get('venue_30') for k in ('home','away')) else {})
        result['examples'].append(dict(score=s, margin=margin, via=sources, total=path['total'],
            handicap=path['handicap'], selection=path['score_selection'], selection_odds=path['selection_odds'],
            exact_odds=path['score_odds'] if path['score_selection'] == s else None,
            venue={k: v['status'] for k,v in sample.items()}))

    for margin, sources in margins.items():
        # For an even margin the smallest 7+ total is eight, not seven.
        for total in ((abs(margin), 5 if margin % 2 else 4, 7 if margin % 2 else 8)
                      if high else (abs(margin), 3 if margin % 2 else 2)):
            example(total, margin, sources)
    # A low zero price also needs the two one-goal counterexamples, even when
    # both analysts start at a draw and the handicap only represents one side.
    if pressure['zero']:
        for margin in (1, -1):
            example(1, margin, ['low_shutout'], direct=True)
    # Odd first-pick margins cannot produce a six-goal score. Retain the
    # reasoned four-goal alternatives' even margins when all four bands agree.
    if pressure['band'] == 'linked' and screen(markets['total_goals']) == 'linked':
        for margin, sources in four_goal_paths.items():
            example(6, margin, ['both_one_more', *dict.fromkeys(sources)], direct=True)
    result['status'] = 'ready'
    return result


def first_reports(pred):
    """Use successful, validated role reports only, not a model-authored comparison."""
    roles = pred.get('role_reports') or {}
    active = {}
    for name in ROLES:
        record = roles.get(name) or {}
        status, report = record.get('status') or {}, record.get('report') or {}
        if (status.get('ok') is True and status.get('row_status') == 'ok'
                and not report.get('is_abstain') and normalize_score(report.get('predicted_score'))):
            active[name] = report
    return active


def fix_slots(pred, previous, risks):
    """Exchange slots, rather than dropping the former third pick on risk promotion."""
    top = [x['score'] for x in pred['top3']]
    stored = set(top)
    chosen = pred['predicted_score']
    displaced = next((x for x in previous if x['score'] not in stored), None)
    cleaned = []
    for item in risks[:3] if isinstance(risks, list) else []:
        if not isinstance(item, dict):
            continue
        score = normalize_score(item.get('score'))
        if score == chosen and displaced:
            score = displaced['score']
            item = dict(score=score, risk_type='原候选换位', prob=None,
                        reason=displaced.get('logic') or '保留原第三项作为反例。')
        if score and score not in stored:
            cleaned.append(item)
            stored.add(score)
    pred['risk_score_candidates'] = cleaned


def summarize_paths(pred):
    """Expose only the actual slots, not the extra referee-only stress tests."""
    ranked = [x['score'] for x in pred['top3']]
    risks = [normalize_score(x.get('score')) for x in pred.get('risk_score_candidates') or []]
    maximum = max(sum(map(int, s.split('-'))) for s in ranked + risks if s)
    first = {k: v['predicted_score'] for k,v in first_reports(pred).items()}
    pressure = pred.get('goal_pressure') or {}
    high = pressure.get('band') == 'linked'
    score = pred['predicted_score']
    band = (pressure.get('goal_range') or {}).get('label')
    different = bool(band and interval(score) != band)
    alternative = next((s for s in ranked[1:] + risks if different and interval(s) == band), None)
    return dict(score_range=interval(score), range_conflict=different, range_alternative=alternative,
                first=first, opposing=[k for k,s in first.items() if outcome(s) != outcome(score)],
                margin=difference(score), ceiling=maximum, tail_gap=high and maximum < 5,
                tail_only_in_risk=high and maximum >= 5 and all(interval(s) != '5+' for s in ranked),
                low_gap=pressure.get('zero') is True and '0-0' not in ranked + risks,
                slots=len(set(ranked + risks)))
