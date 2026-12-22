"""Compare the original ordered alternatives, without consulting results or other fixtures."""
from scripts.linked_markets import score_path
from scripts.secondary_score import outcome
from scripts.research_data import odds


def adjudicate(audit, teams, quotes, picks, before, excluded, conflict, cautions):
    """Augment the single v34 tournament; no second rewrite or unpriced promotions."""
    line = audit['line']
    base = score_path(before, quotes, line)
    t = quotes['total_goals']
    h, a = map(int, before.split('-'))
    venues = [teams[k]['venue_30'] for k in ('home', 'away')]
    n = sum(v['n'] for v in venues)
    high = sum(v['four_plus'] for v in venues)
    pressure = (t['4'] < 5.25 and t['5'] < 10 and t['6'] < 13 and t['7+'] < 23
                and audit['weight_4_plus'] >= .42 and 2*high >= n and min(v['n'] for v in venues) >= 2)
    audit.update(four_support=dict(hits=high, n=n, coupled=pressure), conflicts=conflict)
    for item in audit['comparisons']:
        s = item['score']
        x, y = map(int, s.split('-'))
        item.update(same_direction=outcome(before)==outcome(s), goal_delta=x+y-h-a,
                    rank=audit['before'].index(s)+1 if s in audit['before'] else None)
        if conflict:
            item['blocked'] = '来源冲突，保留原判：' + '、'.join(conflict)
            continue
        if not item['same_direction']:
            item['blocked'] = ('反向缺少有依据的终审候选或已被否决' if audit.get('version') == 'score-transition-v37'
                               else '仅记录反向情景，自动排序不改终审胜平负')
            continue
        if s in excluded:
            item['blocked'] = '已排除或被否决'
            continue
        paths = item['paths']
        # One isolated blank/clean pair is not repeatable evidence of a shutout.
        if any(old and not new and min(paths[side]['attack']['hits'] or 0,
                                      paths[side]['against']['hits'] or 0) < 2
               for side, old, new in [('home', h, x), ('away', a, y)]):
            item['blocked'] = '改判零封需要对手未进球与本方零封分别至少两次'
            continue
        # A genuine exact alternative must have its own price and written rationale.
        # A missing goal path, early veto or conditional injury signal remains binding.
        if (item['blocked'] not in ('矩阵支持不足', '缺少交叉支持') or not picks.get(s, {}).get('trigger')
                or not odds(item['quote']) or not item['ratio'] or not item['baseline_ratio']):
            continue
        if (item['selection'] != s or not odds(base['score_odds']) or cautions(teams, before, s)
                or not all(v['status']=='supported' and (v['distinct_matches'] or 0) >= 2
                           for v in paths.values())):
            continue
        if item['handicap_odds'] > base['handicap_odds']:
            continue
        rule = None
        if (pressure and (x,y)==(h+1,a+1) and 4 <= x+y <= 6 and item['origin'] in ('副选','风险')
                and t[str(x+y)] <= 2*t[base['total']] and item['ratio'] >= .25*item['baseline_ratio']):
            rule = 'same_margin_open'
            reason = (f'净胜差不变，双方各增一球；4、5、6、7+ 四档同时低于筛查线，'
                      f'同场地四球以上 {high}/{n}，双方进攻和对手失球均达到目标。')
        elif (item['rank']==2 and abs(item['goal_delta'])==1 and min(x,y)>0
              and item['total_odds'] < base['total_odds'] and item['quote'] <= base['score_odds']
              and item['ratio'] >= item['baseline_ratio'] and item['ratio'] > 0):
            rule = 'paired_second'
            reason = (f'原次选与主选同向，候选总球报价 {item["total_odds"]:g} 低于原选 {base["total_odds"]:g}；'
                      '让球、比分报价及联合矩阵均不弱，双方攻守路径有实绩。')
        if rule:
            item.update(rule=rule, reason=reason, previous_block=item['blocked'], blocked='',
                        invalidation='首发削弱进攻、节奏回落或让球方向变化时，回看原判。')


def challenge(audit, teams, quotes, picks, before, excluded, reports, cautions):
    """Reopen a structured dissent only on corroboration independent of analyst votes.

    Same-source prices are a consistency test, not multiple pieces of team evidence.
    No new candidate may enter this contest by appearing in a stress example.
    """
    from .score_paths import difference, screen
    line = audit['line']
    base = score_path(before, quotes, line)
    first = {role: report['predicted_score'] for role, report in reports.items()}
    audit['analyst_first'] = first
    if audit.get('conflicts'):
        return
    high = screen(quotes['total_goals']) == 'linked'
    for item in audit['comparisons']:
        s = item['score']
        if not item['blocked'] or s in excluded or not picks.get(s, {}).get('trigger'):
            continue
        opposite = not item['same_direction']
        backed = [r for r, candidate in first.items() if candidate == s]
        if opposite:
            item['dissent_roles'] = backed
            if len(first) != 2 or not backed or item['rank'] not in (2, 3):
                item['blocked'] = '反向须有完整双初审、至少一份首选及终审有依据的次选或第三项'
                continue
        elif (item['blocked'] not in ('矩阵支持不足', '缺少交叉支持') or not high
              or difference(s) != difference(before) or item['goal_delta'] != 2
              or sum(map(int, s.split('-'))) not in (5, 6, 7)):
            continue
        path = score_path(s, quotes, line)
        if (not odds(path['score_odds']) or not odds(base['score_odds']) or path['score_selection'] != s
                or not item['ratio'] or not item['baseline_ratio'] or cautions(teams, before, s)):
            item['blocked'] = '精确报价、攻守或阵容核对不通过'
            continue
        paths = item['paths']
        # Removing any one match must leave a record on each side of the matchup.
        if any(v['status'] != 'supported' or min(v['attack']['n'], v['against']['n']) < 3
               or min(v['attack']['hits'], v['against']['hits']) < 2 for v in paths.values()):
            item['blocked'] = '两队同场地需各至少三场，目标进球与对手失球各至少两次'
            continue
        if opposite:
            if (path['handicap_odds'] >= base['handicap_odds'] or path['total_odds'] > base['total_odds']
                    or item['ratio'] < item['baseline_ratio'] or not odds(path['result_odds'])
                    or not odds(base['result_odds']) or path['result_odds'] > base['result_odds']):
                item['blocked'] = '反向让球未占优，或胜平负、总球与联合矩阵未共同支持'
                continue
            rule = 'confirmed_dissent'
            reason = ('初审反向首选进入终审前三，双方同场地进失球分别重复出现。'
                      '让球报价更低，胜平负、总球与矩阵均不弱于原选。')
        else:
            if (audit['weight_4_plus'] < .5 or item['ratio'] < .25*item['baseline_ratio']
                    or path['total_odds'] > 2*base['total_odds']):
                item['blocked'] = '净胜差不变，但高球报价结构或比分矩阵不足'
                continue
            rule = 'repeat_margin'
            reason = ('净胜差和让球结算不变，四档齐低且四球以上报价权重过半；'
                      '剔除任意单场后，本方进球和对手失球仍分别有记录。')
        item.update(rule=rule, reason=reason, previous_block=item['blocked'], blocked='',
                    invalidation='若让球变动、首发削弱进攻或同场地实绩不再支持，撤销换位。')
