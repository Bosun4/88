"""One prematch comparison, after v31. No results, fixture names or historical winners."""
from __future__ import annotations

import math
import re
from collections import defaultdict

from .fixture_identity import parse_time
from .goal_peaks import curve, LABELS
from .linked_markets import score_path
from .metrics_ledger import normalize_score
from .research_data import handicap_value, odds
from .secondary_score import EXCLUDE, SCORE, promote_score

VERSION = 'score-transition-v32'
HANDICAP = {'home_cover': '让胜', 'draw': '让平', 'away_cover': '让负'}


def _proposals(pred, ranked):
    """Use structured reasons, not mentions in a price table or rejected text."""
    rejected = {(pred['score_scenarios'].get('matrix_veto') or {}).get('score')}
    text = '。'.join(str(v or '') for v in (pred.get('reason'),
                    (pred.get('reading_summary') or {}).get('verdict'),
                    (pred.get('reading_summary') or {}).get('candidate_comparison')))
    for clause in re.split(r'[，,。；;！？!?\n]', text):
        if EXCLUDE.search(clause.replace('不排除', '')):
            rejected.update(f'{int(h)}-{int(a)}' for h, a in SCORE.findall(clause))
    picks = {}
    for items, field, source in [(ranked, 'logic', '副选'), (pred.get('risk_score_candidates'), 'reason', '风险')]:
        for item in (items or [])[:3]:
            if not isinstance(item, dict):
                continue
            score, why = normalize_score(item.get('score')), item.get(field)
            if not score or score == pred['predicted_score'] or not isinstance(why, str) or not why.strip():
                continue
            if EXCLUDE.search(why.replace('不排除', '')) or not re.search(r'[a-zA-Z一-龥]', why):
                rejected.add(score)
                continue
            picks.setdefault(score, {'origin': source, 'trigger': why.strip()})
    return {s: p for s, p in picks.items() if s not in rejected}, rejected


def over_three(evidence, cutoff, line):
    """Input has passed international.confirmed. Require both markets at one book."""
    capture = parse_time(evidence.get('captured_at'))
    if evidence.get('source') != 'the_odds_api' or not capture or not cutoff or capture > cutoff or not line:
        return []
    books = defaultdict(lambda: defaultdict(list))
    for q in evidence.get('quotes') or []:
        stamp = parse_time(q.get('last_update'))
        book, point = q.get('bookmaker'), q.get('point')
        if (not isinstance(book, str) or not book.strip() or not stamp or stamp > capture
                or not 0 <= (cutoff-stamp).total_seconds() <= 3600
                or type(point) not in (int, float) or not math.isfinite(point)):
            continue
        if q.get('market') in ('totals', 'spreads'):
            books[book][q['market']].append(q)
    support = []
    for name, groups in books.items():
        if len(groups['totals']) != 1 or len(groups['spreads']) != 1:
            continue
        total, spread = groups['totals'][0], groups['spreads'][0]
        if total['point'] != 3 or not 0 < spread['point'] * line or abs(spread['point']) > 1:
            continue
        tp, sp = total.get('prices'), spread.get('prices')
        if not isinstance(tp, dict) or not isinstance(sp, dict):
            continue
        over, under = (odds(tp.get(k)) for k in ('over', 'under'))
        dog, favourite = (odds(sp.get(k)) for k in (('away', 'home') if line < 0 else ('home', 'away')))
        if over and under and dog and favourite and over < under and dog <= favourite:
            support.append(name)
        elif over and under and dog and favourite and (over > under or dog > favourite):
            return []  # do not cherry-pick one company against another
    return sorted(support)


def _venue(teams, score):
    h, a = map(int, score.split('-'))
    home, away = (teams[k]['venue_30'] for k in ('home', 'away'))
    hits = [v['scores_for_against'].get(k, 0) for v, k in ((home, score), (away, f'{a}-{h}'))]
    contrary = any((v['n'] >= 3 and v['scored'] == 0 or rival['n'] >= 3 and rival['clean'] == rival['n'])
                   if goals else (min(v['n'], rival['n']) >= 3 and not v['blank'] and not rival['clean'])
                   for v, rival, goals in [(home, away, h), (away, home, a)])
    return hits, contrary


def _advantage(context, line):
    table = context.get('table') or {}
    fav, dog = ('home', 'away') if line < 0 else ('away', 'home')
    a, b = table.get(fav), table.get(dog)
    if a and b and a['played'] == b['played'] and a['played'] >= 3:
        # Only the competition-specific table, never the generic rank.
        return a['rank'] < b['rank'] and a['points'] - b['points'] >= 3
    f, d = (context['teams'][k]['venue_30'] for k in (fav, dog))
    return min(f['n'], d['n']) >= 3 and f['four_plus']*2 >= f['n'] and d['blank']*2 >= d['n']


def apply_transitions(pred, ranked=None):
    """Resolve one contest; never chain incremental promotions or increase the grade."""
    case, lines = pred.get('score_scenarios') or {}, pred.get('adaptive_lines') or {}
    before = pred.get('predicted_score')
    top = pred.get('top3') or []
    if (pred.get('is_abstain') or not case or 'transition_review' in case or not before
            or normalize_score(before) != before or not top or top[0].get('score') != before):
        return
    audit = case['transition_review'] = dict(version=VERSION, baseline=before, action='keep',
        before=[x['score'] for x in top], comparisons=[], reason='没有同时满足比分、总球及让球条件的替代项。')
    context = lines.get('context') or {}
    quotes = pred.get('market_quotes') or {}
    matrix = (pred.get('joint_matrix_audit') or {}).get('matrix')
    line = handicap_value((pred.get('linked_markets') or {}).get('home_handicap'))
    cutoff, captured = parse_time(pred.get('analysis_cutoff')), parse_time(context.get('captured_at'))
    totals = quotes.get('total_goals') or {}
    shape = curve(totals)
    handicap = quotes.get('handicap') or {}
    if (not shape or not context.get('source') or not captured or not cutoff or captured > cutoff
            or line is None or not quotes.get('correct_score') or not all(odds(handicap.get(k)) for k in HANDICAP)
            or not matrix or len(matrix) != 8 or any(len(r) != 8 or not all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in r) for r in matrix)
            or not (peak := max(map(max, matrix)))):
        audit['reason'] = '赛前来源、八档总球、让球或矩阵不完整，保留原判。'
        return
    teams = context['teams']
    if (case.get('selection') in ('price_balance', 'referee_text', 'reviewed_risk', 'adaptive_lines', 'reviewed_challenger')
            or any('conflict' in g or 'absence_review' in g for g in context['gaps'])
            or any(v.get('short_turnaround') for v in teams.values())):
        audit['reason'] = '已有一次升主线，或存在短休、伤停或数据冲突，暂停再排序。'
        return
    picks, rejected = _proposals(pred, ranked if ranked is not None else top)
    base_total = sum(map(int, before.split('-')))
    cover, dog = ('home_cover', 'away_cover') if line < 0 else ('away_cover', 'home_cover')
    handicap = {k: odds(handicap[k]) for k in HANDICAP}
    cover_edge = handicap[cover] < handicap[dog] and handicap[cover] < handicap['draw']
    fav_edge = _advantage(context, line) if line else False
    books = over_three(pred.get('international_lines') or {}, cutoff, line)
    audit.update(asian_books=books, line=line, centre=shape['centre'], team_edge=fav_edge)
    t = [odds(totals[k]) for k in LABELS]
    def weight(s):
        h, a = map(int, s.split('-'))
        return matrix[h][a]/peak if max(h, a) < 8 else 0

    def compare(s, rule, threshold, why, invalidation, eligible):
        if s == before:
            return
        p = score_path(s, quotes, line)
        hits, contrary = _venue(teams, s)
        problem = ('已排除或被否决' if s in rejected else '缺少对应比分或组合报价' if not odds(p['selection_odds'])
                   else '同场地进球记录相冲突' if contrary else '矩阵支持不足' if weight(s) < threshold
                   else '缺少交叉支持' if not eligible else '')
        item = {'score': s, 'rule': rule, 'ratio': round(weight(s), 4), 'venue_hits': hits,
                'selection': p['score_selection'], 'quote': p['selection_odds'], 'total': p['total'],
                'handicap': HANDICAP[p['handicap']], 'handicap_odds': p['handicap_odds'],
                'blocked': problem, 'reason': why, 'invalidation': invalidation,
                **picks.get(s, {'origin': '跨玩法推算'})}
        audit['comparisons'].append(item)

    def orient(h, a):
        return f'{h}-{a}' if line < 0 else f'{a}-{h}'

    # The 7+ bucket cannot be converted to a single exact seven-goal score.
    extreme = abs(line) >= 2 and t[7] <= 7 and t[6] <= 9 and shape['centre'] >= 4
    if extreme and base_total < 6:
        for h, a in ((6,0), (5,1), (4,2), (7,0), (6,1), (5,2)):
            s = orient(h, a)
            joint = cover_edge and h-a > abs(line) and sum(shape['mass'][6:]) >= .23
            backed = s in picks or (fav_edge and h+a == 6)
            compare(s, 'tail', .40, f'六球 {t[6]:g}、7+ {t[7]:g}，重心 {shape["centre"]:.2f}。'
                    '深让一方有穿盘支持，比较零封与失球后的净胜差；7+ 覆盖多个比分。',
                    '让方收缩、首发轮换或受让方进球会改变高球分配。', joint and backed)
    # Closely priced adjacent totals, with an actual choice between net margins.
    if (abs(line) >= 2 and base_total < 4 and t[4] <= 4.05 and t[4] <= t[3]*1.06
            and shape['median'] >= 4 and t[5] < 7):
        for h, a in ((4,0), (3,1)):
            s = orient(h, a)
            compare(s, 'four', .65, f'三球 {t[3]:g} 与四球 {t[4]:g}，五球 {t[5]:g}。'
                    f'{orient(4,0)} 与 {orient(3,1)} 同为四球，优先核对让方能否穿盘。',
                    '若领先后控速或受让方扳回一球，需重查三球和让平。',
                    cover_edge and h-a > abs(line) and s in picks and (fav_edge or t[6] <= 9))
    price22 = odds(quotes['correct_score'].get('2-2'))
    draw = odds((quotes.get('result') or {}).get('draw'))
    if abs(line) == 1 and price22 and price22 <= 13 and 4 <= t[4] <= 5.25:
        paired = bool(books and draw and draw <= 3.5)
        structured = price22 < 10 and '2-2' in picks and draw and draw <= 3.9
        compare('2-2', 'draw_four', .60, f'2-2 报 {price22:g}，四球 {t[4]:g}，平局 {draw or "缺报"}。'
                + ('同公司大 3 及受让方有支持，三球走盘，四球以上赢盘。' if paired else '按小样本假设复核双方追平，亚盘未提供联合确认。'),
                '若一方缺乏进球支持，或让方穿盘更受支持，撤销高球平局判断。',
                handicap[dog] < handicap[cover] and handicap[dog] < handicap['draw'] and (paired or structured))
    # Non-template alternatives: a verified adjacent crossing / peak or a repeated
    # venue pattern is required. A lower standalone quote is not a trigger.
    ladder = lines.get('goal_ladder') or {}
    targets = set(ladder.get('peak_hits', []))
    targets.update(c['to'] for c in ladder.get('crossings', []) if c['from'] == LABELS[min(7, base_total)])
    checked = {x['score'] for x in audit['comparisons']}
    for s in picks:
        if s in checked or s in ('1-1', '2-2') or not odds(quotes['correct_score'].get(s)):
            continue
        path = score_path(s, quotes, line)
        hits, _ = _venue(teams, s)
        repeated = min(hits) >= 1 and min(t['venue_30']['n'] for t in teams.values()) >= 3
        band = LABELS.index(path['total'])
        adjacent = (path['total'] in targets and abs(band - base_total) <= 1
                    and t[band] <= 1.1*t[min(base_total, 7)])
        if not repeated and not adjacent:
            continue
        compare(s, 'secondary', .8, '两队同场地都出现过这一比分。' if repeated else '总球进入通过前后段检验的峰值或相邻档。',
                '复核同场地样本、阵容和让球结算；出现相反记录时取消替换。',
                weight(s) >= .9*weight(before) and path['handicap_odds'] <= score_path(before, quotes, line)['handicap_odds'])
    candidates = [v for v in audit['comparisons'] if not v['blocked']]
    if not candidates:
        if audit['comparisons']:
            audit['reason'] = '保留原主线：' + '、'.join(dict.fromkeys(v['blocked'] for v in audit['comparisons'])) + '。'
        return
    # Resolve the goal regime first, then compare exact scores WITHIN it.
    winner = max(candidates, key=lambda v: (v['rule'] == 'tail', v['ratio'], sum(v['venue_hits'])))
    s = winner['score']
    reason = winner['reason'] + f"{s} 为{winner['total']}球，{winner['handicap']}报 {winner['handicap_odds']:g}。"
    if winner['rule'] in ('tail', 'four') and fav_edge:
        reason += '本赛事积分差或同场地记录支持让方。'
    if winner['selection'] != s:
        reason += f"{winner['selection']}为组合报价，不能当作具体比分赔率。"
    audit.update(action='promote', chosen=s, reason=reason, origin=winner['origin'], rule=winner['rule'],
                 invalidation=winner['invalidation'], baseline_selection=case.get('selection'))
    if 'price_balance' in case:
        audit['previous_balance'] = case.pop('price_balance')
    promote_score(pred, case, audit, {'score': s, 'reason': reason}, 'score_transition')
    pred['decision_source'] = 'gpt_panel:score_transition'
    audit['after'] = [v['score'] for v in pred['top3']]
