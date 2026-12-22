"""Rolling, cutoff-safe total-price evidence and competition-specific match facts."""
from collections import Counter
from datetime import timedelta
import re

from scripts.goal_peaks import LABELS, curve, lower, peak_model, signals as goal_signals

from scripts.fixture_identity import fixture_key, kickoff_time, parse_time
from scripts.research_data import valid_url, handicap_value
from scripts.draw_evidence import verified_venue_rows
from scripts.linked_markets import score_path

# Research boundaries, not favorite scores. 7+ is an open bin.
BANDS = {'0': (11, 9), '4': (5.25, 4.3), '5': (10, 8.75), '6': (13, 9), '7+': (23, 7)}


def count(rows, band):
    target = int(band.rstrip('+'))
    return {'n': len(rows), 'exact': sum(min(goals, 7) == target for goals in rows),
            'zone': sum(goals <= 2 if target == 0 else goals >= target for goals in rows),
            'five_six': sum(goals in (5, 6) for goals in rows)}


def scan(samples, band, broad, key):
    # Discover an inclusive decimal cut only in earlier match days. Require
    # support on both sides and confirm lift on separate, more recent days.
    days = sorted({d for d, price, goals in samples})
    if len(days) < 5:
        return None
    split = days[int(len(days)*.7)]
    prior = [(p, g) for d, p, g in samples if d < split]
    recent = [(p, g) for d, p, g in samples if d >= split]
    best = None
    for cut in sorted({p for p, g in prior if p < broad}):
        section = count([g for p, g in prior if p <= cut], band)
        rest = count([g for p, g in prior if p > cut], band)
        if min(section['n'], rest['n']) < 8 or section[key] < 2:
            continue
        gain = lower(section[key], section['n']) - rest[key]/rest['n']
        if gain > 0 and (best is None or gain > best[0]):
            best = (gain, cut, section, rest)
    if best is None:
        return None
    _, cut, train, other = best
    test = count([g for p, g in recent if p <= cut], band)
    control = count([g for p, g in recent if p > cut], band)
    confirmed = (min(test['n'], control['n']) >= 5 and test[key] >= 2 and
                 test[key]/test['n'] > control[key]/control['n'])
    return {'cut': cut, 'train': train, 'other': other, 'test': test, 'control': control,
            'split': str(split), 'confirmed': confirmed}


def prior_sample(row, history, observations, cutoff):
    end = min(cutoff, kickoff_time(row) or cutoff)
    sample, local, seen = [], [], set()
    current = fixture_key(row)
    for identity, source, league, when, totals, digest in history:
        if (not source or source != row.get('source') or identity == current or identity in seen
                or not end - timedelta(days=90) <= when < end or len(totals) != 8):
            continue
        results = {s for at, s in observations.get(digest, ()) if when+timedelta(minutes=90) <= at < end}
        if len(results) != 1:
            continue
        seen.add(identity)
        goals = sum(map(int, results.pop().split('-')))
        sample.append((when.date(), totals, goals))
        if league == row.get('league'):
            local.append((totals, goals))
    return end, sample, local


def rolling(row, history, observations, cutoff):
    end, sample, local = prior_sample(row, history, observations, cutoff)
    bands = {}
    for band, (broad, reference) in BANDS.items():
        rows = [(day, prices[band], goals) for day, prices, goals in sample]
        bands[band] = {'watch': broad, 'reference': reference,
                       'at_price': count([g for d, p, g in rows if p == reference], band),
                       'within': count([g for d, p, g in rows if p <= reference], band),
                       'league': count([g for prices, g in local if prices[band] <= reference], band),
                       'exact_cut': scan(rows, band, broad, 'exact'),
                       'zone_cut': scan(rows, band, broad, 'zone')}
    from scripts.score_paths import screen
    pressure = {}
    for _, prices, goals in sample:
        group = screen(prices)
        if group:
            bucket = pressure.setdefault(group, dict(n=0, high=0, seven=0, low=0))
            bucket['n'] += 1
            bucket['high'] += goals >= 4
            bucket['seven'] += goals >= 7
            bucket['low'] += goals <= 2
    return {'pressure_history': pressure, 'as_of': end.isoformat(), 'n': len(sample), 'league_n': len(local), 'days': 90,
            'source': row.get('source'), 'league': row.get('league'), 'bands': bands,
            'goal_ladder': peak_model(sample, BANDS),
            'league_goals': dict(Counter(str(min(g, 7)) if g < 7 else '7+' for _, g in local))}


def complete_news(value):
    text = ' '.join(str(value or '').split())[:900]
    stop = max((text.rfind(c) for c in '。！？!?'), default=-1)
    return text[:stop+1] if stop >= 0 else ''


def standings(row):
    # The supplier also returns domestic positions for continental fixtures.
    # Only read the current fixture's explicitly named competition and both sides.
    text = str(row.get('baseface') or '').split('\n')[0][:330]
    league = row.get('league')
    if not league or not (league in text[:50] or
                          (league == '欧协联' and '欧洲协会联赛' in text[:50])):
        return {}
    result = {}
    for side, label in [('home', '主队'), ('away', '客队')]:
        found = re.search(label+r'([^；。\d]{0,18})(\d{1,2})场积(\d{1,3})分[，, ]*排(?:在|名)?第?(\d{1,3})', text)
        if not found and row.get(side+'_team'):
            found = re.search('('+re.escape(row[side+'_team'])+r')(\d{1,2})场积(\d{1,3})分[，, ]*排(?:在|名)?第?(\d{1,3})', text)
        if not found:
            return {}
        name = found[1].strip()
        if name and (not row.get(side+'_team') or row[side+'_team'] not in name):
            return {}
        played, points, rank = map(int, found.groups()[1:])
        if not rank or not played or points > 3*played:
            return {}
        result[side] = {'played': played, 'points': points, 'rank': rank}
    number = re.search(r'第(\d+)轮', text[:54])
    result['round'] = int(number[1]) if number else None
    result['rank_conflict'] = any(row.get(s+'_rank') not in (None, 0, result[s]['rank']) for s in ('home','away'))
    return result


def style(rows):
    scores = Counter(f'{gf}-{ga}' for gf, ga, _ in rows)
    return {'n': len(rows), 'blank': sum(gf == 0 for gf, ga, _ in rows),
            'scored': sum(gf > 0 for gf, ga, _ in rows), 'clean': sum(ga == 0 for gf, ga, _ in rows),
            'four_plus': sum(gf+ga >= 4 for gf, ga, _ in rows), 'scores_for_against': dict(scores.most_common(4)),
            'goals_for': [gf for gf, _, _ in rows], 'goals_against': [ga for _, ga, _ in rows],
            'competitions': dict(Counter(comp for _, _, comp in rows))}


def extract_context(row, league):
    until, start = parse_time(row.get('analysis_cutoff')), kickoff_time(row)
    captured = parse_time(row.get('captured_at'))
    fresh = bool(start and captured and until and captured <= until < start and valid_url(row.get('source_url'))
                 and row.get('source') in ('wencai','sporttery'))
    table = standings(row) if fresh else {}
    from scripts.schedule_check import observed_rank
    from scripts.espn_table import confirmed_table
    secondary = confirmed_table(row) if fresh else {}
    if not table and secondary:
        table = {**secondary['table'], 'source':'espn', 'source_url':secondary['source_url'],
                 'captured_at':secondary['captured_at'], 'season':secondary['season']}
    facts = {'table': table, 'official_rank_note': observed_rank(row) if fresh else {},
             'teams': {}, 'gaps': [], 'source': row.get('source') if fresh else None,
             'source_url': row.get('source_url') if fresh else None, 'captured_at': row.get('captured_at') if fresh else None}
    if (row.get('official_comparison') or {}).get('line_changed'):
        facts['gaps'].append('official_handicap_conflict')
    if secondary and table.get('source') != 'espn' and any(
            table[side][k] != secondary['table'][side][k] for side in ('home','away') for k in ('rank','points','played')):
        facts['gaps'].append('espn_standings_conflict')
    intel = row.get('intelligence') or {}
    details = row.get('fixture_details') or {}
    venue = verified_venue_rows(row.get('recent_form') or {}, row.get('analysis_cutoff'))
    for side, field in [('home', 'h_inj'), ('away', 'g_inj')]:
        team = league.get(side, {})
        verified = {key: (team.get(key) or {}).get('value') for key in
                    ('rank', 'played', 'points', 'remaining_matches', 'title_gap', 'europe_gap', 'relegation_cushion')}
        if verified['rank'] and table and any(verified[k] != table[side][k] for k in ('points','rank')):
            facts['gaps'].append(side+'_standings_conflict')
        nxt = (row.get('next_schedule') or {}).get(side) or (team.get('next_fixture') or {}).get('value') or {}
        future = parse_time(nxt.get('kickoff_at'))
        hours = round((future-start).total_seconds()/3600, 1) if future and start else None
        rest = ((row.get('recent_form') or {}).get(side) or {}).get('rest_days')
        if rest is None:
            rest = (team.get('rest_days') or {}).get('value')
        roster = (details.get('injuries') or {}).get('records') or []
        absent = [str((item.get('player') or {}).get('name')) for item in roster if isinstance(item, dict)
                  and row.get(side+'_id') and (item.get('team') or {}).get('id') == row.get(side+'_id')
                  and (item.get('player') or {}).get('name') and (item.get('player') or {}).get('type') == 'Missing Fixture']
        raw = str(intel.get(field) or '') if fresh else ''
        reported = len(re.findall(r'(?<!\S)(?:受伤|停赛)(?=\s|$)', raw))
        if not venue[side]:
            facts['gaps'].append(side+'_venue_unknown')
        if len(set(absent)) >= 4 or reported >= 4:
            facts['gaps'].append(side+'_absence_review')
        facts['teams'][side] = {'verified_table': verified, 'venue_30': style(venue[side]),
            'rest_days': rest, 'next_hours': hours, 'next_opponent': nxt.get('opponent'),
            'short_turnaround': bool((hours is not None and hours <= 84) or (isinstance(rest,(int,float)) and rest <= 3)),
            'missing_players': sorted(set(absent)), 'reported_absence_mentions': reported or None,
            'rotation': (team.get('rotation') or {}).get('value') or 'unknown', 'motivation': 'unknown'}
    for side, t in facts['teams'].items():
        board = t['verified_table']
        remaining = board['remaining_matches']
        scenarios = []
        if remaining is not None:
            for key in ('title_gap', 'europe_gap', 'relegation_cushion'):
                gap = board[key]
                if gap is not None:
                    scenarios.append({'boundary': key, 'points_gap': gap, 'remaining': remaining,
                                      'max_additional_points': remaining*3,
                                      'within_one_win': abs(gap) <= 3})
        t['stakes'] = scenarios
        signal = []
        if t['short_turnaround']:
            signal.append('短休或下场间隔不足，核实主力轮换')
        if any(s['within_one_win'] for s in scenarios):
            signal.append('与积分边界相差不超过一胜，核对同分规则与竞争对手赛程')
        if t['missing_players'] or t['reported_absence_mentions']:
            signal.append('对照伤停名单与首发，核查替补位置')
        t['check'] = signal
    facts['confirmed_lineup'] = bool(details.get('confirmed_lineup'))
    if not facts['confirmed_lineup']:
        facts['gaps'].append('lineups_unknown')
    if not table and not all(facts['teams'][s]['verified_table']['rank'] for s in ('home','away')):
        facts['gaps'].append('table_unknown')
    if fresh:
        intro = complete_news(row.get('expert_intro'))
        if re.search('伤|停赛|缺阵|缺席|缺战|复出', intro):
            facts['gaps'].append('check_absence_list')
            intro = ''  # report player status from the dedicated lists only
        facts['match_observation'] = intro if len(intro) <= 600 else ''
        facts['reported_form'] = {}
        for side, label in [('home','主队'), ('away','客队')]:
            name = row.get(side+'_team')
            if not name:
                continue
            record = re.search(label+re.escape(name)+r'近(\d+)场(?:赛事|比赛)?(\d+)胜(\d+)平(\d+)负', str(row.get('baseface') or ''))
            if record:
                n, w, d, l = map(int, record.groups())
                if n == w+d+l and 1 <= n <= 20:
                    facts['reported_form'][side] = {'n':n,'w':w,'d':d,'l':l}
    return facts


def build_lines(row, quotes, league):
    context = extract_context(row, league)
    history = row.get('adaptive_history') or {}
    stamp = parse_time(history.get('as_of'))
    if (not stamp or stamp > parse_time(row['analysis_cutoff']) or history.get('league') != row.get('league')
            or history.get('source') != row.get('source')):
        history = {}
    totals, prices = quotes['total_goals'], quotes['correct_score']
    line = handicap_value(row.get('give_ball'))
    bands = {}
    for key, (watch, reference) in BANDS.items():
        value = totals.get(key)
        ref = history.get('bands', {}).get(key) or {}
        signals = []
        for target in ['zone_cut','exact_cut']:
            result = ref.get(target) or {}
            if value and result.get('confirmed') and value <= result['cut']:
                signals.append(target)
        bands[key] = {'quote': value, 'watch': watch, 'reference': reference,
                      'level': 'missing' if not value else 'confirmed' if signals else
                      'tight' if value <= reference else 'watch' if value < watch else 'outside',
                      'recent_support': signals, 'history': ref}
    complete = len(totals) == 8
    ranges = {}
    if complete:
        inv = {key: 1/v for key,v in totals.items()}
        for label, group in [('0–2','012'),('3–4','34'),('5','5'),('6+',['6','7+'])]:
            ranges[label] = round(sum(inv[k] for k in group)/sum(inv.values()), 5)
    kind = 'open' if len(quotes['result']) == 3 else (
        'handicap_only' if not quotes['result'] and len(quotes['handicap']) == 3 and line is not None else 'incomplete')
    if kind != 'open':
        context['gaps'].append('no_full_result_market')
    plans = {}
    if complete and line is not None and prices:
        def inspect(score):
            return score_path(score, quotes, line)
        # Total T and a handicap draw imply H=(T-line)/2, A=(T+line)/2.
        if quotes['handicap'].get('draw'):
            plans['handicap_draw'] = [inspect(f'{(t-line)//2}-{(t+line)//2}') for t in range(7)
                if t >= abs(line) and (t-line)%2 == 0]
        if totals['0'] < 11:
            plans['low'] = [inspect(k) for k in ('0-0','1-0','0-1','1-1') if k in prices]
        if totals['4'] < 5.25:
            plans['four'] = [inspect(f'{4-i}-{i}') for i in range(5) if f'{4-i}-{i}' in prices]
        if abs(line) >= 2 and totals['6'] <= 9 and totals['7+'] <= 7:
            plans['deep'] = [inspect(f'{i}-{j}' if line < 0 else f'{j}-{i}')
                             for i,j in [(5,0),(6,0),(5,1),(6,1),(7,0)]]
    return {'version': 'v31', 'market_type': kind, 'bands': bands, 'ranges': ranges, 'context': context,
            'goal_curve': curve(totals) if context['source'] else {},
            'pressure_history': history.get('pressure_history', {}),
            'goal_ladder': goal_signals(history.get('goal_ladder'), totals) if context['source'] else {},
            'paths': plans, 'league_goals': history.get('league_goals', {}),
            'as_of': history.get('as_of'), 'league_n': history.get('league_n', 0), 'n': history.get('n', 0)}


def apply_lines(pred, *, audit_only=False):
    """Rerank once before publication. Retain the original decision and all alternatives."""
    lines = pred.get('adaptive_lines') or {}
    matrix = (pred.get('joint_matrix_audit') or {}).get('matrix')
    top = pred.get('top3') or []
    if (not lines or pred.get('is_abstain') or 'decision' in lines or not top or
            not matrix or not lines.get('ranges') or not lines['context'].get('source')):
        return
    paths = lines['paths']
    teams = lines['context']['teams']
    before = [x['score'] for x in top]
    def weight(score):
        h, a = map(int, score.split('-'))
        return matrix[h][a] if h < len(matrix) and a < len(matrix[h]) else 0
    baseline = before[0]
    choice, why = None, ''
    # A quoted 'other' is a group, never an individual 6-0 price. Compare both
    # clean-sheet and concession paths in the joint distribution, on either side.
    if paths.get('deep') and lines['ranges']['6+'] >= .25:
        valid = [p for p in paths['deep'] if p['total']=='6' and p['selection_odds'] and p['handicap_odds']]
        if valid:
            path = max(valid, key=lambda p: weight(p['score']))
            if weight(path['score']) >= .5*max(map(max, matrix)):
                choice = path['score']
                why = f"深让与六球、7+ 同时低价；{choice} 对应{path['score_selection']}，对照零封与失球。"
    if not choice and paths.get('low') and lines['bands']['0']['level'] in ('confirmed','tight'):
        choice = max((p['score'] for p in paths['low']), key=weight, default=None)
        why = '低球区间收紧，比较零封、互交白卷及双方进球。'
    if not choice and paths.get('handicap_draw'):
        items = [p for p in paths['handicap_draw'] if p['score_odds'] and p['handicap_odds'] <= 3.5
                 and p['total_odds'] <= min(pred['market_quotes']['total_goals'].values())*1.06]
        if items:
            choice = max(items, key=lambda p: weight(p['score']))['score']
            why = '总球低价与让平净胜差相交，复核双方进球路径。'
    # Only compare one step from the actual baseline. Multiple overlapping
    # prices do not multiply a matrix weight or create a second promotion.
    ladder = lines.get('goal_ladder') or {}
    h0, a0 = map(int, baseline.split('-'))
    current = LABELS[min(h0+a0, 7)]
    next_band = next((v['to'] for v in ladder.get('crossings', []) if v['from'] == current), None)
    targets = set(ladder.get('peak_hits', []))
    if next_band:
        targets.add(next_band)
    if not choice and targets:
        neighbours = []
        for score in pred['market_quotes']['correct_score']:
            if not re.fullmatch(r'[0-9]+-[0-9]+', score):
                continue
            total = LABELS[min(sum(map(int, score.split('-'))), 7)]
            if total in targets:
                neighbours.append((weight(score), score, total))
        if neighbours:
            value, option, band = max(neighbours)
            if value > 0 and value >= .8*max(map(max, matrix)):
                choice = option
                why = (f'{current}→{band} 球的两档报价符合历史衔接条件，复核 {option}。'
                       if band == next_band else f'{band} 球落入动态峰值区间，联合比分矩阵支持复核 {option}。')
    if not choice:
        # Range evidence is not an exact-band signal. Compare all supported
        # neighbouring totals before choosing the best concrete score.
        candidates = []
        for band in ('4','5','6','7+'):
            if not lines['bands'][band]['recent_support'] and lines['bands'][band]['level'] != 'tight':
                continue
            at_least = int(band.rstrip('+'))
            mode = 'zone_cut' in lines['bands'][band]['recent_support']
            for score in pred['market_quotes']['correct_score']:
                if '-' not in score:
                    continue
                goals = sum(map(int,score.split('-')))
                if (goals >= at_least if mode or band == '7+' else goals == at_least):
                    candidates.append((weight(score),score,band))
        if candidates:
            value, option, band = max(candidates)
            if value >= .8*max(map(max,matrix)):
                choice = option
                why = f'{band}球报价触发复核，比较让球、总球与具体比分。'
    audit = lines['decision'] = {'before': before, 'candidate': choice, 'reason': why, 'action': 'keep'}
    if audit_only:
        audit['action'] = 'compare_only'
        return
    if not choice or choice == baseline or weight(choice) <= 0:
        return
    h, a = map(int, choice.split('-'))
    home, away = (teams[s]['venue_30'] for s in ('home','away'))
    support = home['scores_for_against'].get(choice, 0)+away['scores_for_against'].get(f'{a}-{h}', 0)
    feasible = all((team['scored'] and rival['clean'] < rival['n']) if goals else
                   (team['blank'] or rival['clean']) for team,rival,goals in [(home,away,h),(away,home,a)])
    audit.update(venue_matches=support, compatible=bool(feasible))
    candidate = {'score': choice, 'prob': None, 'logic': why}
    blocked = lines['context']['table'].get('rank_conflict') or any(t['short_turnaround'] for t in teams.values()) or any(
        'absence_review' in code or 'conflict' in code for code in lines['context']['gaps'])
    if (not blocked and min(home['n'],away['n']) >= 3 and feasible and support >= 2
            and weight(choice) >= .95*max(map(max,matrix)) and weight(choice) > weight(baseline)
            and (pred['score_scenarios'].get('matrix_veto') or {}).get('score') != choice
            and not pred['score_scenarios'].get('price_balance', {}).get('promoted')):
        from scripts.secondary_score import promote_score
        audit.update(action='promote', baseline=baseline, version='v31')
        promote_score(pred, pred['score_scenarios'], audit, {'score':choice,'reason':why}, 'adaptive_lines')
        pred['decision_source'] = 'gpt_panel:adaptive_lines'
    elif (choice not in before and len(before) == 3 and weight(choice) >= .5*max(map(max,matrix))
          and (weight(choice) > weight(before[-1]) or (paths.get('deep') and h+a==6 and
               all(sum(map(int,s.split('-'))) < 6 for s in before)))):
        pred['top3'][-1] = candidate
        audit['action'] = 'third'
    audit['after'] = [x['score'] for x in pred['top3']]
    if before != audit['after']:
        previous = pred['score_scenarios'].pop('price_balance', None)
        if previous:
            audit['previous_balance'] = previous


def validate_text(pred, evidence):
    """Check display copy against the normalized packet, retaining raw referee records."""
    result = evidence['market_quotes']['result']
    warnings = pred.setdefault('validation_warnings', [])
    summary = pred.get('reading_summary') or {}
    if result.get('draw') and result.get('away') and result['draw'] < result['away']:
        def scrub(text):
            if not isinstance(text,str):
                return text
            return re.sub(r'平(?:局)?(?:指数|赔率|赔)(?:明显|相对)?偏高', '平赔低于客胜报价', text)
        for section in (summary, pred.get('market_interpretation') or {}, pred):
            for k in list(section) if section is not pred else ['reason']:
                if k in section and scrub(section[k]) != section[k]:
                    section[k] = scrub(section[k])
                    warnings.append('relative_draw_wording_corrected')
    for side, title in (('home','主队'), ('away','客队')):
        team = evidence['adaptive_lines']['context']['teams'][side]
        n = len(team['missing_players'])
        mentions = team['reported_absence_mentions'] or 0
        if max(n, mentions) >= 4:
            note = (f'{title}缺阵名单有{n}人。' if n >= 4 else f'{title}伤停栏有{mentions}条标记，待核实出场情况。')
            summary['context'] = note + str(summary.get('context',''))
            warnings.append(side+'_absences_review')
    pred['reading_summary'] = summary
