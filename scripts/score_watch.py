"""Detect degenerate score batches after publication gating. Never redistribute scores."""
from collections import Counter
from scripts.metrics_ledger import normalize_score


def total(score):
    return sum(map(int, score.split('-')))


def audit_round(rows):
    live = [r for r in rows if r['prediction'].get('analysis_policy') in ('score-first-v33','score-first-v34','score-first-v36','score-first-v37')
            and r['prediction'].get('prematch_status') == 'eligible' and not r['prediction'].get('is_abstain')
            and normalize_score(r['prediction'].get('predicted_score'))]
    if not live:
        return None
    preds = [r['prediction'] for r in live]
    scores = Counter(p['predicted_score'] for p in preds)
    n = len(preds)
    audits = [(p.get('score_scenarios') or {}).get('transition_review') or {} for p in preds]
    two_three = sum(2 <= total(p['predicted_score']) <= 3 for p in preds)
    gpt = [s for p in preds if (s := normalize_score(p.get('gpt_score')))]
    common = scores['2-1'] + scores['2-0']
    warnings = []
    if n >= 5:
        if two_three == n:
            warnings.append('全部主线仅两三球')
        if common * 2 >= n:
            warnings.append('2-1 和 2-0 占一半以上')
        if max(scores.values()) * 2 >= n:
            warnings.append('单一比分占一半以上')
        if len(gpt) == n and all(2 <= total(s) <= 3 for s in gpt):
            warnings.append('GPT 终审全部集中在两三球')
    held = 0
    for row, p, audit in zip(live, preds, audits):
        if not audit.get('reviewed') or not audit.get('comparisons'):
            code = 'score_comparison_incomplete'
        elif (p.get('path_review') or {}).get('tail_gap') and (p.get('path_review') or {}).get('range_conflict'):
            code = 'unresolved_total_range_and_tail'
        elif warnings and two_three == n and (audit.get('weight_4_plus', 0) >= .42 or audit.get('weight_0_2', 0) >= .5):
            code = 'concentrated_round_unresolved'
        else:
            continue
        held += int(bool(p.get('recommend_gate_pass')))
        p.update(recommend_gate_pass=False, bet_action='no_bet')
        p.setdefault('recommendation', {}).update(is_recommended=False, bet_action='no_bet')
        reasons = p.setdefault('recommend_gate_reasons', [])
        if code not in reasons:
            reasons.append(code)
        from scripts.gates import record_gate
        record_gate(p, 'score_distribution', code)
        for key in ('is_recommended', 'is_strict_recommended', 'is_top4_candidate'):
            row[key] = False
    return dict(n=n, scores=dict(scores), common=common, two_three=two_three,
                mitigated=sum(bool((p.get('collapse_mitigation') or {}).get('replacement')) for p in preds),
                gpt_two_three=sum(2 <= total(s) <= 3 for s in gpt), gpt_n=len(gpt),
                four_plus=sum(total(s) >= 4 for s in scores.elements()),
                reviewed=sum(bool(a.get('reviewed') and a.get('comparisons')) for a in audits),
                path_reviews=sum(bool(p.get('path_review')) for p in preds),
                range_conflicts=sum(bool((p.get('path_review') or {}).get('range_conflict')) for p in preds),
                tail_gaps=sum(bool((p.get('path_review') or {}).get('tail_gap')) for p in preds),
                changed=sum(a.get('action') == 'promote' for a in audits), held=held, warnings=warnings)
