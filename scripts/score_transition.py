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


def _vetoed(text, *, structured=None, v36=False):
    """Do not mistake a leave-one-out check or rejection of an ordering for a veto."""
    for clause in re.split(r'[，,。；;！？!?\n]', text):
        clause = clause.replace('不排除', '')
        if v36:
            # Only remove the sample-operation phrase. Keep separate, explicit vetoes.
            clause = re.sub(r'(?<!明确)剔除\s*(?:历史|上次|该|这场|那场)?\s*'
                            r'(?:异常|极端)?(?:主场|客场)?(?:大胜|大败|场|比分)?\s*'
                            r'(?:' + SCORE.pattern + r')?\s*(?:记录|一役|样本)?(?:之后|以后|后|仍|再看)',
                            '', clause)
            clause = re.sub(r'不采纳\s*' + SCORE.pattern + r'\s*(?:优先于|排在|优于)\s*'
                            + SCORE.pattern + r'(?:的排序|之前)?', '', clause)
        if EXCLUDE.search(clause):
            scores = {f'{int(h)}-{int(a)}' for h, a in SCORE.findall(clause)}
            if structured is None:
                yield from scores
            elif not v36 or not scores or structured in scores:
                yield structured


def _proposals(pred, ranked):
    """Use structured reasons, not mentions in a price table or rejected text."""
    rejected = {(pred['score_scenarios'].get('matrix_veto') or {}).get('score')}
    text = '。'.join(str(v or '') for v in (pred.get('reason'),
                    (pred.get('reading_summary') or {}).get('verdict'),
                    (pred.get('reading_summary') or {}).get('candidate_comparison')))
    v36 = pred.get('analysis_policy') in ('score-first-v36', 'score-first-v37')
    rejected.update(_vetoed(text, v36=v36))
    picks = {}
    for items, field, source in [(ranked, 'logic', '副选'), (pred.get('risk_score_candidates'), 'reason', '风险')]:
        for item in (items or [])[:3]:
            if not isinstance(item, dict):
                continue
            score, why = normalize_score(item.get('score')), item.get(field)
            if not score or score == pred['predicted_score'] or not isinstance(why, str) or not why.strip():
                continue
            if any(_vetoed(why, structured=score, v36=v36)) or not re.search(r'[a-zA-Z一-龥]', why):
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


CURRENT = 'score-transition-v33'


def _cautions(teams, before, score):
    """Require actual support on the affected side, not a blanket injury veto."""
    old, new = [list(map(int, s.split('-'))) for s in (before, score)]
    for i, (side, opponent, name) in enumerate((('home', 'away', '主队'), ('away', 'home', '客队'))):
        team = teams[side]
        if not team.get('short_turnaround') and len(team.get('missing_players') or []) < 4:
            continue
        mine, rival = (teams[k]['venue_30'] for k in (side, opponent))
        if new[i] > old[i] and not (min(mine['n'], rival['n']) >= 2
                and any(n >= new[i] for n in mine.get('goals_for', []))
                and any(n >= new[i] for n in rival.get('goals_against', []))):
            return name + '短休或多人缺阵，追加进球缺少本方进球和对手失球记录'
        if new[1-i] < old[1-i] and not (min(mine['n'], rival['n']) >= 2
                and any(n <= new[1-i] for n in mine.get('goals_against', []))
                and any(n <= new[1-i] for n in rival.get('goals_for', []))):
            return name + '短休或多人缺阵，防守改善缺少同场地记录'
    return ''


def _review_pool(pred, picks, rejected, low, high):
    """Only final structured candidates or explicit prematch cross-checks, never prose mentions."""
    case = pred['score_scenarios']
    lines = pred['adaptive_lines']
    baseline = pred['predicted_score']
    def add(score, origin):
        score = normalize_score(score)
        if score and score != baseline and score not in rejected:
            picks.setdefault(score, {'origin': origin})
    add((lines.get('decision') or {}).get('candidate'), '区间对照')
    add(((case.get('price_balance') or {}).get('candidate') or {}).get('score'), '报价对照')
    add(case.get('matrix_candidate'), '矩阵对照')
    if low:
        for score in ('0-0', '1-0', '0-1', '1-1'):
            add(score, '低球对照')
    if high:
        for score in ('2-2', '3-1', '1-3', '4-0', '0-4', '3-2', '2-3'):
            add(score, '高球对照')


def side_paths(teams, score):
    """Independent denominators, never treat unobserved as 0 hits or multiply counts."""
    result = {}
    for side, rival, target in zip(('home','away'), ('away','home'), map(int,score.split('-'))):
        def sample(team, field):
            venue = teams[team]['venue_30']
            values = venue.get(field) or []
            if not values or len(values) != venue['n'] or not all(type(g) is int and g>=0 for g in values):
                return {'n':0,'hits':None}
            return {'n':len(values),'hits':sum((g >= target if target else g == 0) for g in values)}
        attack, defense = sample(side,'goals_for'), sample(rival,'goals_against')
        status = ('unknown' if min(attack['n'],defense['n']) < 2 else
                  'supported' if attack['hits'] and defense['hits'] else 'unsupported')
        venue = teams[side]['venue_30']
        conceded = int(score.split('-')[1 if side=='home' else 0])
        pairs = zip(venue.get('goals_for',[]),venue.get('goals_against',[]))
        distinct = sum((gf>=target if target else gf==0) or (ga>=conceded if conceded else ga==0)
                       for gf,ga in pairs)
        result[side] = dict(target=target, attack=attack, against=defense, status=status,
                            distinct_matches=distinct if venue['n'] else None)
    return result


def path_objection(paths, rule, before):
    for (side, name), original in zip((('home','主队'),('away','客队')), map(int,before.split('-'))):
        item = paths[side]
        # A deep, concentrated tail still needs market corroboration. Sparse venue samples
        # do not rule out an unprecedented margin. Check the opponent's shutout path.
        if rule in ('tail','four') and item['status']=='unknown':
            continue  # independent deep-line tests already passed; missing is not negative
        if rule == 'tail' and item['target'] > 1:
            continue
        if (rule == 'draw_four' and item['status']=='supported' and item['distinct_matches']==1):
            return name+'攻守依据仅来自同一场比赛，无法交叉确认互进两球'
        if item['status'] == 'supported' or (rule == 'secondary' and item['target']==original):
            continue
        event = f"至少{item['target']}球" if item['target'] else '未进球'
        detail = '样本不足' if item['status']=='unknown' else '本方进球与对手失球未同时支持'
        return name+event+'：'+detail
    return ''


def _review_extra(picks, audit, before, quotes, teams, line, t, compare, extreme):
    """Compare each untested path once. These thresholds are hypotheses, not calibrated odds."""
    split = audit['version'] in ('score-transition-v34', 'score-transition-v36', 'score-transition-v37')
    checked = {x['score'] for x in audit['comparisons']}
    base_total = sum(map(int, before.split('-')))
    home, away = (teams[k]['venue_30'] for k in ('home', 'away'))
    venues = (home, away)
    n = sum(v['n'] for v in venues)
    four = sum(v['four_plus'] for v in venues)
    both = min(v['n'] for v in venues) >= 2
    high = audit['weight_4_plus']
    low = audit['weight_0_2']
    coupled = high >= .42 and t[4] <= 4.4 and t[4] <= 1.30*t[3] and t[5] <= 6.75
    for s, item in picks.items():
        if s in checked:
            continue
        h, a = map(int, s.split('-'))
        path = score_path(s, quotes, line)
        priced = bool(odds(path['score_odds']))
        structured = 'trigger' in item
        supported = all(any(k >= goals for k in v.get('goals_for', []))
                        and any(k >= goals for k in rival.get('goals_against', []))
                        for v, rival, goals in ((home, away, h), (away, home, a)) if goals)
        if h+a <= 1:
            blank = [v['blank'] and rival['clean'] for v,rival,g in ((home, away, h), (away, home, a)) if not g]
            # Above the 11 screen, a low-game profile and repeated blanks on both sides
            # can reopen 0-0; an isolated short price alone cannot trigger it.
            repeated_nil = split and h+a == 0 and all(v['blank']>=2 and v['clean']>=2 for v in venues)
            valid = (base_total > h+a and (t[0] < 11 or repeated_nil) and low >= .50 and both and all(blank)
                     and supported and (structured or min(home['n'], away['n']) >= 3))
            compare(s, 'low', .6, f'零球 {t[0]:g}、一球 {t[1]:g}；0–2 球报价权重 {low:.1%}。'
                    f'同场地主客未进球 {home["blank"]}/{home["n"]}、{away["blank"]}/{away["n"]}，'
                    f'零封 {home["clean"]}/{home["n"]}、{away["clean"]}/{away["n"]}。',
                    '若任一方前场恢复、后防减员或出现早球，低球依据减弱。', priced and valid)
        elif (split and structured and 2 <= h+a <= 4 and h+a<=base_total and abs(h+a-base_total)<=1
              and s!='2-2' and not extreme):
            # A documented alternative can win on both venue histories plus settlement.
            # Do not derive a draw from a handicap loss alone.
            baseline = score_path(before,quotes,line)
            here, _ = _venue(teams,s)
            there, _ = _venue(teams,before)
            handicap_ok = odds(path['handicap_odds']) <= odds(baseline['handicap_odds'])
            verified = (both and min(here)>=1 and min(v['n'] for v in venues)>=3 and sum(here)>sum(there)
                        and t[h+a] <= t[base_total] and handicap_ok)
            compare(s,'redistribute',.8,f'同场地双方分别出现过该比分 {here[0]}/{home["n"]}、{here[1]}/{away["n"]} 次；'
                    f'原选共 {sum(there)} 次。同步核对总球与让球结算。',
                    '若双方攻守分配、总球或让球存在反证，保留原判。',priced and verified)
        elif 4 <= h+a <= 6 and h != a and base_total < h+a and not extreme:
            # A cover, a handicap push and an underdog hold settle differently.
            book = quotes['handicap']
            best = min(odds(book[k]) for k in HANDICAP)
            aligned = odds(path['handicap_odds']) == best
            repeated = both and four * 2 >= n
            margin = (path['handicap'] == 'draw' and abs(line) >= 2 and repeated
                      and min(odds(book['home_cover']), odds(book['away_cover'])) >= 2 and high >= .45)
            depth = (h+a == 4 or (h+a == 5 and t[5] <= 6 and t[6] <= 10)
                     or (h+a == 6 and t[6] <= 9 and t[7] < 13))
            evidence = repeated or (high >= .5 and aligned and t[6] <= 9)
            valid = (coupled and depth and (aligned or margin) and evidence and
                     (structured or (both and supported and repeated)) and (h+a == 4 or supported))
            why = (f'三至五球 {t[3]:g} / {t[4]:g} / {t[5]:g}，4+ 报价权重 {high:.1%}。'
                   + (f'同场地近 30 天 {four}/{n} 场达到四球。' if n else '同场地样本缺失，仅有报价和原候选依据。')
                   + ('净胜差刚好抵消让球，两侧让胜负报价接近。' if margin else
                      '让球结算方向有报价支持。' if aligned else '让球结算支持较弱。'))
            compare(s, 'open_play', .60 if h+a == 4 else .45, why,
                    '若领先后控速、反击受阻或首发削弱进攻，重新核对较低一档。', priced and valid)
        else:
            compare(s, 'contrast', 0, f'与原选 {before} 比较总球、让球及同场地记录。',
                    '仅有单项低价或有条件的情景，不能据此替换。', False)


def apply_transitions(pred, ranked=None, *, full_review=False):
    """Resolve one contest; never chain incremental promotions or increase the grade."""
    case, lines = pred.get('score_scenarios') or {}, pred.get('adaptive_lines') or {}
    before = pred.get('predicted_score')
    top = pred.get('top3') or []
    if (pred.get('is_abstain') or not case or 'transition_review' in case or not before
            or normalize_score(before) != before or not top or top[0].get('score') != before):
        return
    v36 = full_review and pred.get('analysis_policy') in ('score-first-v36', 'score-first-v37')
    split = v36 or (full_review and pred.get('analysis_policy') == 'score-first-v34')
    v37 = full_review and pred.get('analysis_policy') == 'score-first-v37'
    version = ('score-transition-v37' if v37 else 'score-transition-v36' if v36 else 'score-transition-v34' if split
               else CURRENT if full_review else VERSION)
    audit = case['transition_review'] = dict(version=version, baseline=before, action='keep',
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
    if split:
        audit['baseline_paths'] = side_paths(teams,before)
    if full_review:
        audit.update(weight_4_plus=round(sum(shape['mass'][4:]), 6), weight_0_2=round(sum(shape['mass'][:3]), 6),
                     cautions={k: dict(mentions=v.get('reported_absence_mentions'),
                                       verified_missing=len(v.get('missing_players') or []),
                                       short_rest=bool(v.get('short_turnaround'))) for k,v in teams.items()})
    if split and (pred.get('official_comparison') or {}).get('line_changed'):
        audit['reason'] = '两次报价让球值不同，暂停自动替换并等待核实。'
        return
    if (case.get('selection') in ('price_balance', 'referee_text', 'reviewed_risk', 'adaptive_lines', 'reviewed_challenger')
            or (not v36 and any('conflict' in g or (not full_review and 'absence_review' in g) for g in context['gaps']))
            or (not full_review and any(v.get('short_turnaround') for v in teams.values()))):
        audit['reason'] = '已有一次升主线或存在数据冲突。' if full_review else '已有一次升主线，或存在短休、伤停或数据冲突，暂停再排序。'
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
        if full_review:
            problem = problem or _cautions(teams, before, s)
        item = {'score': s, 'rule': rule, 'ratio': round(weight(s), 4), 'venue_hits': hits,
                'selection': p['score_selection'], 'quote': p['selection_odds'], 'total': p['total'],
                'handicap': HANDICAP[p['handicap']], 'handicap_odds': p['handicap_odds'],
                'blocked': problem, 'reason': why, 'invalidation': invalidation,
                **picks.get(s, {'origin': '跨玩法推算'})}
        if full_review:
            item.update(baseline_ratio=round(weight(before), 4), total_odds=p['total_odds'])
        if split:
            item['paths'] = side_paths(teams,s)
            reason = path_objection(item['paths'],rule,before)
            if rule=='open_play' and abs(line)>=2 and fav_edge and cover_edge and audit['weight_4_plus']>=.5:
                if all(v['status']!='unsupported' for v in item['paths'].values()):
                    reason = ''
            if reason and (not problem or problem=='缺少交叉支持'):
                item['blocked'] = reason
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
                    '比较深让方零封与失球后的净胜差；7+ 覆盖多个比分。',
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
    if abs(line) == 1 and price22 and price22 <= 13 and (4 <= t[4] <= 5.25 or (full_review and t[4] < 4)):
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
        if full_review and (band <= 1 or band >= 4) and not adjacent:
            continue  # use the dedicated low / high checks, never an unrelated peak
        compare(s, 'secondary', .8, '两队同场地都出现过这一比分。' if repeated else '总球进入通过前后段检验的峰值或相邻档。',
                '复核同场地样本、阵容和让球结算；出现相反记录时取消替换。',
                weight(s) >= .9*weight(before) and path['handicap_odds'] <= score_path(before, quotes, line)['handicap_odds'])
    if full_review:
        audit['excluded'] = sorted(s for s in rejected if s and s != before)
        _review_pool(pred, picks, rejected, split or t[0] < 11, t[4] < 5.25 or t[7] < 23)
        _review_extra(picks, audit, before, quotes, teams, line, t, compare, extreme)
        audit['reviewed'] = True
    if v36:
        from scripts.score_contest import adjudicate
        adjudicate(audit, teams, quotes, picks, before, rejected,
                   [g for g in context['gaps'] if 'conflict' in g], _cautions)
    if v37:
        from scripts.score_contest import challenge
        from scripts.score_paths import first_reports
        challenge(audit, teams, quotes, picks, before, rejected, first_reports(pred), _cautions)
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
    risks = pred.get('risk_score_candidates') or []
    promote_score(pred, case, audit, {'score': s, 'reason': reason}, 'score_transition')
    if v37:
        from scripts.score_paths import fix_slots
        fix_slots(pred, top, risks)
    pred['decision_source'] = 'gpt_panel:score_transition'
    audit['after'] = [v['score'] for v in pred['top3']]
    if full_review and pred['score_refine_audit']['direction_shift']:
        pred['ai_original_direction'] = score_path(before, quotes, line)['result']
