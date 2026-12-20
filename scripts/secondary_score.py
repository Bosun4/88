"""Compare one evidenced alternative per method against the same prematch baseline."""
from __future__ import annotations

import math
import re

from .fixture_identity import parse_time
from .metrics_ledger import normalize_score
from .research_data import odds

VERSION = 'secondary-score-v1'
METHODS = ('referee_text', 'reviewed_risk')
SCORE = re.compile(r'(?<![\d.])(\d{1,2})\s*[-:：－–]\s*(\d{1,2})(?![\d.])')
SUPPORT = re.compile(r'最强反证|首要反证|最强对手|首要备选|第一备选|首选备选|次选|防平|防冷|备选')
EXCLUDE = re.compile(r'排除|淘汰|不选|剔除|不支持|不宜|舍弃|放弃|驳回|未选|不采纳|不保留|不作为|不作|不列|不取|未入选|不入选|不把|不再考虑')


def side_candidates(pred, quotes):
    """Use published selections with a reason, never infer a pick from a price table."""
    primary = normalize_score(pred.get('predicted_score'))
    prices = quotes.get('correct_score') or {}
    totals = quotes.get('total_goals') or {}
    def proposal(item, field):
        if not isinstance(item, dict):
            return None
        score = normalize_score(item.get('score'))
        why = item.get(field)
        if not score or score == primary or not isinstance(why, str) or not why.strip():
            return None
        goals = sum(map(int, score.split('-')))
        price = odds(prices.get(score))
        if not price or not odds(totals.get(str(goals) if goals < 7 else '7+')):
            return None
        return {'score': score, 'reason': why.strip(), 'quoted_odds': price}

    selected = {}
    for item in (pred.get('top3') or [])[:3]:
        if value := proposal(item, 'logic'):
            selected.setdefault(value['score'], value)
    risks = {}
    for item in (pred.get('risk_score_candidates') or [])[:3]:
        if value := proposal(item, 'reason'):
            risks.setdefault(value['score'], value)
            selected.setdefault(value['score'], value)

    result = {}
    endorsed = {}
    rejected = set()
    for clause in re.split(r'[，,。；;！？!?\n]', str(pred.get('reason') or '')):
        mentioned = {f'{int(h)}-{int(a)}' for h, a in SCORE.findall(clause)}
        if EXCLUDE.search(clause):
            rejected.update(mentioned)
            continue
        if len(mentioned) != 1 or not SUPPORT.search(clause):
            continue
        score = next(iter(mentioned))
        if score in selected and score != pred.get('gpt_score'):
            endorsed[score] = {**selected[score], 'excerpt': clause.strip()}
    for score in rejected:
        endorsed.pop(score, None)
    if len(endorsed) == 1:
        result['referee_text'] = next(iter(endorsed.values()))
    challenger = (pred.get('score_scenarios') or {}).get('challenger') or {}
    score = challenger.get('score')
    if challenger.get('reviewed') is True and score in risks and score not in rejected:
        result['reviewed_risk'] = risks[score]
    return result


def empty_counts():
    return {method: {'samples': 0, 'gained': 0, 'lost': 0, 'direction_gained': 0, 'direction_lost': 0}
            for method in METHODS}


def outcome(score):
    h, a = map(int, score.split('-'))
    return 'home' if h > a else 'away' if h < a else 'draw'


def count_case(counts, baseline, candidates, actual):
    for method in METHODS:
        candidate = (candidates.get(method) or {}).get('score')
        if not normalize_score(candidate) or candidate == baseline:
            continue
        c = counts[method]
        c['samples'] += 1
        c['gained'] += candidate == actual
        c['lost'] += baseline == actual
        original, changed, settled = map(outcome, (baseline, candidate, actual))
        c['direction_gained'] += changed == settled and original != settled
        c['direction_lost'] += original == settled and changed != settled


def qualifies(c):
    """One-sided exact paired sign test, 0.05 divided across the two fixed rules."""
    wins, losses = c.get('gained'), c.get('lost')
    n = c.get('samples')
    if not all(type(v) is int and v >= 0 for v in (wins, losses, n, c.get('direction_gained'), c.get('direction_lost'))):
        return False
    if wins + losses > n or wins <= losses or c['direction_gained'] < c['direction_lost']:
        return False
    # CDF at 'losses' under Binomial(wins + losses, 1/2), in log space.
    terms = [math.lgamma(wins + losses + 1) - math.lgamma(i + 1) - math.lgamma(wins + losses - i + 1)
             - (wins + losses) * math.log(2) for i in range(losses + 1)]
    return math.fsum(math.exp(term) for term in terms) <= .05 / len(METHODS)


def decide(candidates, history):
    eligible = [m for m in METHODS if m in candidates and qualifies(history.get(m, {}))]
    if not eligible:
        return None
    def net_rate(m):
        c = history[m]
        return (c['gained'] - c['lost']) / c['samples']
    return max(eligible, key=net_rate)


def register_comparison(pred, quotes, feedback, *, audit_only=False):
    baseline = pred.get('predicted_score')
    case = pred.get('score_scenarios') or {}
    if pred.get('is_abstain') or not normalize_score(baseline) or case.get('policy') != 'joint-refine-v30':
        return
    if case.get('secondary_review', {}).get('version') == VERSION:
        return
    candidates = side_candidates(pred, quotes)
    as_of = parse_time(feedback.get('as_of'))
    cutoff = parse_time(pred.get('analysis_cutoff'))
    history = feedback.get('secondary_comparison') or {}
    verified = (feedback.get('scope') == 'strict_forward' and feedback.get('policy') == case['policy']
                and history.get('version') == VERSION
                and as_of and cutoff and as_of <= cutoff)
    counts = history.get('counts', {}) if verified else {}
    veto = (case.get('matrix_veto') or {}).get('score')
    eligible = {key: item for key, item in candidates.items() if item['score'] != veto}
    method = decide(eligible, counts)
    audit = {'version': VERSION, 'baseline': baseline, 'baseline_selection': case.get('selection'),
             'candidates': candidates, 'counts': counts, 'as_of': feedback.get('as_of') if verified else None,
             'selected_method': method}
    case['secondary_review'] = audit
    if audit_only:
        audit['comparison_only'] = True
        return
    if not method:
        return
    promote_score(pred, case, audit, candidates[method], method)


def promote_score(pred, case, audit, selected, method):
    baseline = audit['baseline']
    score = selected['score']
    h, a = map(int, score.split('-'))
    direction = outcome(score)
    label = {'home': '主胜', 'away': '客胜', 'draw': '平局'}[direction]
    original = case.get('gpt') or baseline
    previous_audit = pred.get('score_refine_audit') or {}
    pred['score_refine_audit'] = {'policy': audit['version'], 'ai_score': original, 'final_score': score,
                                  'changed': original != score, 'direction_shift': outcome(original) != direction,
                                  'reason': method, 'before_secondary': previous_audit}
    pred.update(predicted_score=score, predicted_label=score, final_direction=direction,
                result=label, display_direction=label, expected_total_goals=h+a,
                btts='yes' if h and a else 'no', both_score='是' if h and a else '否',
                decision_source='gpt_panel:price_balance' if method == 'price_balance' else 'gpt_panel:secondary_score')
    case.update(primary=score, selection=method)
    if (case.get('challenger') or {}).get('score') == score:
        audit['original_challenger'] = case['challenger']
        case.update(challenger=None, status='promoted_challenger')
    pred['top3'] = ([{'score':score, 'prob':None, 'logic':selected['reason']}]
                    + [item for item in pred['top3'] if item.get('score') != score])[:3]
    # The recommendation was issued for a different exact score.
    rec = pred['recommendation']
    tier = pred.get('recommendation_tier', 'D')
    tier = tier if tier in ('C','D') else 'C'
    rec.update(tier=tier, is_recommended=False, bet_action='no_bet')
    pred.update(recommendation_tier=tier, recommend_gate_pass=False)
    from scripts.gates import record_gate
    reason = 'price_balance_changed' if method == 'price_balance' else 'secondary_score_changed'
    pred.setdefault('recommend_gate_reasons', []).append(reason)
    record_gate(pred, method, reason, 'C')
    risks = pred.get('risk_score_candidates') or []
    remaining = [item for item in risks if normalize_score(item.get('score') if isinstance(item, dict) else item) != score]
    if len(remaining) != len(risks):
        audit['original_risk_scores'] = risks
        pred['risk_score_candidates'] = remaining
