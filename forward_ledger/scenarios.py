"""Compare the three saved scores on the same strictly pre-kickoff fixture set."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from scripts import auto_actuals, espn_results
from scripts.team_names import TEAM_NAME_MAPPING
from scripts.fixture_identity import kickoff_time, match_actual, parse_time
from scripts.metrics_ledger import normalize_score, score_channels
from scripts.linked_markets import prior_quotes, compare_quotes, linked_markets, price_group, score_path
from scripts.research_data import markets, handicap_value
from scripts.goal_anchors import summarize_anchors
from scripts.research_data import ResearchStore, valid_url
from scripts import secondary_score
from scripts import score_balance
from scripts.draw_evidence import matrix_to_draw, rewrite_counts, count_rewrite, count_one_one

POLICY = 'joint-refine-v30'


def direction(score):
    home, away = map(int, score.split('-'))
    return (home > away) - (home < away)


def verified_half_time(half, final):
    half = normalize_score(half)
    if half and all(int(h) <= int(f) for h, f in zip(half.split('-'), final.split('-'))):
        return half
    return None


def rank_counts():
    return {name: dict.fromkeys(('samples', 'primary_hits', 'alternative_hits',
                                'direction_gained', 'direction_lost'), 0)
            for name in ('second', 'third', 'one_less_same', 'one_less_shift')}


def count_ranks(groups, primary, alternatives, actual):
    if not primary:
        return
    for name, score in zip(('second', 'third'), alternatives):
        keys = [name]
        if name == 'second':
            delta = [int(a) - int(b) for a, b in zip(primary.split('-'), score.split('-'))]
            if sorted(delta) == [0, 1]:
                keys.append('one_less_same' if direction(primary) == direction(score) else 'one_less_shift')
        for key in keys:
            counts = groups[key]
            counts['samples'] += 1
            counts['primary_hits'] += primary == actual
            counts['alternative_hits'] += score == actual
            counts['direction_gained'] += direction(score) == direction(actual) != direction(primary)
            counts['direction_lost'] += direction(primary) == direction(actual) != direction(score)


def count_v36(groups, pred, actual):
    """Evaluate only real v36 first locks, pairing each change with its own original."""
    if pred.get('analysis_policy') != 'score-first-v36' or pred.get('is_abstain'):
        return
    case = pred.get('score_scenarios') or {}
    audit = case.get('transition_review') or {}
    first, risk = score_channels(pred)
    original = normalize_score(case.get('gpt'))
    if not first or not original or case.get('primary') != first:
        return
    ranked = list(dict.fromkeys(s for x in (pred.get('top3') or [])[:3]
                   if (s := normalize_score(x.get('score') if isinstance(x, dict) else x)) and s != first))[:2]
    groups['settled'] += 1
    groups['direction'] += direction(first) == direction(actual)
    groups['original'] += original == actual
    groups['primary'] += first == actual
    groups['top3'] += actual in [first, *ranked]
    groups['risk_only'] += actual in risk and actual not in [first, *ranked]
    groups['high'] += sum(map(int,actual.split('-'))) >= 4
    groups['detected'] += min(sum(map(int,s.split('-'))) for s in (first,actual)) >= 4
    if ranked:
        groups['paired'] += 1
        groups['first_paired'] += first == actual
        groups['second'] += ranked[0] == actual
    if first != original:
        groups['changed'] += 1
        groups['gained'] += first == actual
        groups['lost'] += original == actual
        groups['shifted'] += direction(first) != direction(original)
        groups['from_risk'] += audit.get('origin') == '风险'
        groups['from_ranked'] += audit.get('origin') == '副选'


def path_counters():
    return dict.fromkeys(('settled', 'primary', 'direction', 'top3', 'risk_only', 'handicap_n',
        'handicap', 'total', 'margin', 'btts', 'high', 'detected', 'above', 'seven', 'above_seven',
        'range_n', 'range_hits', 'baseline_hits', 'range_gained', 'range_lost', 'screen_n',
        'screen_hits', 'screen_false', 'changed', 'gained', 'lost', 'split', 'opposing_hit'), 0)


def count_paths(groups, pred, actual, line):
    """First locks and frozen replays call this with entirely separate accumulators."""
    from scripts.score_paths import difference, interval
    from scripts.score_watch import total
    case = pred.get('score_scenarios') or {}
    first, risk = score_channels(pred)
    original = normalize_score(case.get('gpt'))
    if (pred.get('analysis_policy') != 'score-first-v37' or pred.get('is_abstain') or not original
            or not first or first != case.get('primary')):
        return
    ranked = [first] + [s for item in (pred.get('top3') or [])[:3]
                        if isinstance(item, dict) and (s := normalize_score(item.get('score'))) and s != first][:2]
    risk = [s for s in risk if s not in ranked][:3]
    ceiling = max(map(total, ranked + risk))
    goals = total(actual)
    groups['settled'] += 1
    groups['primary'] += first == actual
    groups['top3'] += actual in ranked
    groups['risk_only'] += actual in risk
    groups['direction'] += direction(first) == direction(actual)
    groups['total'] += min(7, total(first)) == min(7, goals)
    groups['margin'] += difference(first) == difference(actual)
    groups['btts'] += all(map(int, first.split('-'))) == all(map(int, actual.split('-')))
    if line is not None:
        def settlement(score):
            adjusted = difference(score) + line
            return (adjusted > 0) - (adjusted < 0)
        groups['handicap_n'] += 1
        groups['handicap'] += settlement(first) == settlement(actual)
    groups['high'] += goals >= 4
    groups['detected'] += goals >= 4 and total(first) >= 4
    groups['above'] += goals >= 4 and goals > ceiling
    groups['seven'] += goals >= 7
    groups['above_seven'] += goals >= 7 and goals > ceiling
    pressure = pred.get('goal_pressure') or {}
    label = (pressure.get('goal_range') or {}).get('label')
    if pressure.get('status') == 'ready' and label in ('0-2', '3-4', '5+'):
        new, old = label == interval(actual), interval(first) == interval(actual)
        groups['range_n'] += 1
        groups['range_hits'] += new
        groups['baseline_hits'] += old
        groups['range_gained'] += new and not old
        groups['range_lost'] += old and not new
    if pressure.get('status') == 'ready' and pressure.get('band') == 'linked':
        groups['screen_n'] += 1
        groups['screen_hits'] += goals >= 4
        groups['screen_false'] += goals < 4
    if first != original:
        groups['changed'] += 1
        groups['gained'] += first == actual
        groups['lost'] += original == actual
    reports = (pred.get('path_review') or {}).get('first') or {}
    if len(reports) == 2 and len({direction(s) for s in reports.values()}) == 2:
        groups['split'] += 1
        groups['opposing_hit'] += any(direction(s) == direction(actual) != direction(first) for s in reports.values())


def summarize(entries, results, cutoff):
    known = [r for r in results if r.get('period') == '90min' and valid_url(r.get('source_url'))
             and (observed := parse_time(r.get('published_at'))) and observed <= cutoff
             and normalize_score(r.get('actual_score'))]
    hits = dict.fromkeys(('primary', 'gpt', 'challenger'), 0)
    channels = {name: {'samples': 0, 'hits': 0} for name in
                ('primary', 'gpt', 'direction', 'gpt_direction', 'structured_risk',
                 'reviewed_challenger', 'matrix_only_challenger', 'ranked_alternatives')}
    shifts = dict.fromkeys(('samples', 'gpt_direction_only', 'final_direction_only',
                           'gpt_exact_only', 'final_exact_only'), 0)
    high_goals = dict.fromkeys(('samples', 'actual_four_plus', 'primary_four_plus', 'both_four_plus'), 0)
    price_history = prior_quotes(entries)
    eligible = {digest for *_, digest in price_history}
    anchor_samples = []
    tail_review, price_review = {}, {}
    ranks = rank_counts()
    v37 = path_counters()
    v36 = dict.fromkeys(('settled','direction','original','primary','top3','risk_only','paired','first_paired',
                         'second','changed','gained','lost','shifted','from_risk','from_ranked','high','detected'), 0)
    secondary_counts = secondary_score.empty_counts()
    balance_counts = score_balance.empty_results()
    balance_groups = score_balance.empty_results(score_balance.GROUPS)
    balance_published = 0
    draw_shifts = rewrite_counts()
    one_one = {}
    locked_decisions = dict.fromkeys(('samples', 'promoted', 'gained', 'lost'), 0)
    games, seen = [], set()
    pending = unpaired = paired_count = 0
    for entry in entries:
        key = entry.get('fixture_key')
        row = entry.get('prediction_snapshot') or {}
        kickoff = kickoff_time(row)
        locked = parse_time(entry.get('locked_at_utc'))
        if (not key or key in seen or not entry.get('strict_forward') or not kickoff or
                not locked or locked >= kickoff or locked > cutoff):
            continue
        seen.add(key)
        pred = row.get('prediction') or {}
        case = pred.get('score_scenarios') or {}
        if case.get('policy') != POLICY or pred.get('is_abstain'):
            continue
        primary, risks = score_channels(pred)
        gpt = normalize_score(case.get('gpt'))
        alt = case.get('challenger') or {}
        challenger = normalize_score(alt.get('score'))
        paired = bool(primary and gpt and challenger)
        unpaired += int(not paired)
        actual = match_actual(row, [r for r in known if
                              parse_time(r['published_at']) >= kickoff + timedelta(minutes=90)])
        if not actual:
            pending += 1
            continue
        score = normalize_score(actual['actual_score'])
        actual_dir = direction(score)
        draw_change = matrix_to_draw(case)
        count_rewrite(draw_shifts, draw_change, score)
        count_one_one(one_one, row, locked, score)
        scores = {'primary': primary, 'gpt': gpt, 'challenger': challenger}
        ranked = []
        top3 = pred.get('top3')
        if isinstance(top3, list):
            for item in top3[:3]:
                candidate = normalize_score(item.get('score') if isinstance(item, dict) else item)
                if candidate and candidate != primary and candidate not in ranked:
                    ranked.append(candidate)
        # The primary always consumes a slot, even if an old top3 omitted it.
        ranked = ranked[:2]
        count_ranks(ranks, primary, ranked, score)
        if entry.get('predicted_score') == primary:
            count_v36(v36, pred, score)
            count_paths(v37, pred, score, handicap_value(row.get('give_ball')))
        if paired:
            paired_count += 1
            for name, value in scores.items():
                hits[name] += value == score
        outcomes = {}
        if ranked:
            outcomes['ranked_alternatives'] = score in ranked
        if primary:
            outcomes.update(primary=primary == score, direction=direction(primary) == actual_dir)
            actual_high = sum(map(int, score.split('-'))) >= 4
            primary_high = sum(map(int, primary.split('-'))) >= 4
            high_goals['samples'] += 1
            high_goals['actual_four_plus'] += actual_high
            high_goals['primary_four_plus'] += primary_high
            high_goals['both_four_plus'] += actual_high and primary_high
        if gpt:
            outcomes.update(gpt=gpt == score, gpt_direction=direction(gpt) == actual_dir)
        if risks:
            outcomes['structured_risk'] = score in risks
        if challenger and isinstance(alt.get('reviewed'), bool):
            kind = 'reviewed_challenger' if alt['reviewed'] else 'matrix_only_challenger'
            outcomes[kind] = challenger == score
        for name, hit in outcomes.items():
            channels[name]['samples'] += 1
            channels[name]['hits'] += hit
        if primary and gpt and direction(gpt) != direction(primary):
            shifts['samples'] += 1
            shifts['gpt_direction_only'] += direction(gpt) == actual_dir
            shifts['final_direction_only'] += direction(primary) == actual_dir
            shifts['gpt_exact_only'] += gpt == score
            shifts['final_exact_only'] += primary == score
        quotes = markets(row)
        if primary:
            audit = case.get('secondary_review') or {}
            if audit.get('version') == secondary_score.VERSION:
                baseline, candidates = audit['baseline'], audit['candidates']
                locked_decisions['samples'] += 1
                selected = (candidates.get(audit.get('selected_method')) or {}).get('score')
                if selected and selected == primary and selected != baseline:
                    locked_decisions['promoted'] += 1
                    locked_decisions['gained'] += primary == score
                    locked_decisions['lost'] += baseline == score
            else:
                baseline, candidates = primary, secondary_score.side_candidates(pred, quotes)
            secondary_score.count_case(secondary_counts, baseline, candidates, score)
        cross = linked_markets(quotes, row.get('give_ball'), compare_quotes(row, price_history, locked), locked)
        total = sum(map(int, score.split('-')))
        bands = quotes['total_goals']
        if entry['entry_sha256'] in eligible:
            anchor_samples.append((bands, score))
            balance = score_balance.published_audit(pred, row, locked, quotes)
            if balance:
                balance_published += 1
                score_balance.count_result(balance_counts, balance, score, balance_groups)
        if len(bands) == 8:
            n = len(cross['historical_tail']['code_matches'])
            overlap = price_review.setdefault('5/6/7+', {}).setdefault(str(n),
                dict.fromkeys(('samples','four_plus','seven_plus'), 0))
            overlap['samples'] += 1
            overlap['four_plus'] += total >= 4
            overlap['seven_plus'] += total >= 7
        for band, boundary in (('7+', 15), ('0', 9)):
            if len(bands) != 8:
                continue
            low = bands[band] < boundary if band == '7+' else bands[band] <= boundary
            counts = tail_review.setdefault(band, {}).setdefault('low' if low else 'other',
                dict.fromkeys(('samples','actual_band','actual_draw','primary_band','risk_band'), 0))
            price_counts = price_review.setdefault(band, {}).setdefault(price_group(band, bands[band]),
                dict.fromkeys(('samples', 'four_plus', 'seven_plus', 'draw', 'zero'), 0))
            price_counts['samples'] += 1
            price_counts['four_plus'] += total >= 4
            price_counts['seven_plus'] += total >= 7
            price_counts['draw'] += actual_dir == 0
            price_counts['zero'] += total == 0
            def in_band(goals):
                return goals >= 7 if band == '7+' else goals == 0
            counts['samples'] += 1
            counts['actual_band'] += in_band(total)
            counts['actual_draw'] += actual_dir == 0
            counts['primary_band'] += bool(primary and in_band(sum(map(int, primary.split('-')))))
            counts['risk_band'] += any(in_band(sum(map(int, r.split('-')))) for r in risks)
        half = verified_half_time(actual.get('half_time_score'), score)
        line = handicap_value(row.get('give_ball'))
        settlement = score_path(score, quotes, line)
        games.append({
            **({'half_time_score': half} if half else {}),
            'home_handicap': line, 'handicap_result': settlement['handicap'],
            'total_selection': settlement['total'], 'score_selection': settlement['score_selection'],
            'fixture_key': key, 'lock_hash': entry['entry_sha256'], 'locked_at': locked.isoformat(),
            'league': row.get('league'), 'home_team': row.get('home_team'), 'away_team': row.get('away_team'),
            'kickoff_at': kickoff.isoformat(), **scores, 'paired': paired,
            'matrix_to_draw': draw_change,
            'reviewed': alt.get('reviewed'), 'risk_scores': risks, 'ranked_alternatives': ranked, 'outcomes': outcomes,
            'actual_score': score, 'period': '90min', 'observed_at': actual['published_at'],
            'source_url': actual['source_url'], 'linked_markets': cross,
        })
    return {'policy': POLICY, 'scope': 'strict_forward', 'as_of': cutoff.isoformat(),
            'samples': paired_count, 'hits': hits, 'settled': len(games), 'pending': pending,
            'rank_comparison': ranks, 'v36_first_locks': v36, 'v37_first_locks': v37, 'matrix_to_draw': draw_shifts,
            'anchor_review': summarize_anchors(anchor_samples),
            'price_groups_review': score_balance.price_groups(anchor_samples),
            'balance_settlement': {'version': score_balance.VERSION, 'counts': balance_counts,
                                   'by_score': balance_groups, 'published_n': balance_published},
            'published_one_one': one_one,
            'secondary_comparison': {'version': secondary_score.VERSION, 'counts': secondary_counts,
                                     'locked_decisions': locked_decisions},
            'unpaired': unpaired, 'channels': channels, 'direction_changes': shifts, 'high_goals': high_goals, 'tail_review': tail_review, 'historical_price_review': price_review, 'games': games}


def collect(data_dir):
    """Recover earlier observations, then look up regulation results by exact date and team."""
    root = Path(data_dir)
    entries = read_verified_entries(root / 'forward_ledger.jsonl')
    previous = root / 'predictions.json'
    old = json.loads(previous.read_text(encoding='utf8')) if previous.exists() else {}
    reports = [old.get('runtime', {}).get('scenario_review', {})]
    snapshot = root / 'forward_review.json'
    if snapshot.exists():
        reports.append(json.loads(snapshot.read_text(encoding='utf8')))
    observations = {}
    for supplement in sorted((root.parent / 'reports').glob('market-comparison-*.json')):
        for game in json.loads(supplement.read_bytes()):
            if game.get('fixture_key') and game.get('lock_hash'):
                observations.setdefault((game['fixture_key'], game['lock_hash']), []).append(game)
    for report in reports:
        if report.get('policy') == POLICY and report.get('scope') == 'strict_forward':
            for game in report.get('games', []):
                observations.setdefault((game.get('fixture_key'), game.get('lock_hash')), []).append(game)
    results = []
    aliases = dict(TEAM_NAME_MAPPING)
    for name in ('team_aliases', 'team_aliases_big5'):
        file = root.parent / 'reports' / 'audit_backfill_20260531' / (name + '.json')
        if file.exists():
            aliases.update(auto_actuals.load_aliases(file))
    from scripts.config import API_FOOTBALL_KEY, API_FOOTBALL_BASE
    from scripts.fixture_identity import api_actual, event_date
    from scripts.self_learn import fetch_actual_results
    cache, unavailable = {}, []
    api_days = set()
    now = datetime.now(timezone.utc)
    store = ResearchStore(root / 'research' / 'history.sqlite')
    try:
        for record in store.records('result'):
            results.append({**record['identity'], 'actual_score': record['score'],
                            **{k: record[k] for k in ('period', 'published_at', 'source_url')}})
    finally:
        store.close()
    for entry in entries:
        row = entry.get('prediction_snapshot') or {}
        prediction = row.get('prediction') or {}
        scenario = prediction.get('score_scenarios') or {}
        if not entry.get('strict_forward') or scenario.get('policy') != POLICY:
            continue
        kickoff = kickoff_time(row)
        league = row.get('league')
        if not kickoff or kickoff + timedelta(minutes=90) > now:
            continue
        for game in observations.get((entry['fixture_key'], entry['entry_sha256']), []):
            observed_at = parse_time(game.get('observed_at'))
            if (observed_at and kickoff + timedelta(minutes=90) <= observed_at <= now
                    and kickoff_time(game) == kickoff
                    and all(game.get(k) == row.get(k) for k in ('league', 'home_team', 'away_team'))
                    and valid_url(game.get('source_url')) and normalize_score(game.get('actual_score'))
                    and game.get('period', '90min') == '90min'):
                results.append({**entry, 'period': '90min', 'actual_score': game['actual_score'],
                                'published_at': game['observed_at'], 'source_url': game['source_url'],
                                'half_time_score': game.get('half_time_score')})
        if match_actual(row, results):
            continue
        if API_FOOTBALL_KEY and row.get('api_football_fixture_id'):
            api_days.add(event_date(row))
        if league not in auto_actuals.CODES:
            continue
        day = auto_actuals.result_event_date(row)
        season = auto_actuals.season_for_date(day)
        code = auto_actuals.CODES[league]
        if (code, season) not in cache:
            try:
                cache[code, season] = auto_actuals.fetch_csv(code, season)
            except (OSError, ValueError) as exc:
                unavailable.append({'league': league, 'season': season, 'error': type(exc).__name__})
                cache[code, season] = []
        home, away = (aliases.get(row.get(k), row.get(k)) for k in ('home_team', 'away_team'))
        dates = {datetime.fromisoformat(day).strftime(fmt) for fmt in ('%d/%m/%Y', '%d/%m/%y')}
        for item in cache[code, season]:
            if (item.get('Date') in dates and item.get('HomeTeam') == home and item.get('AwayTeam') == away):
                score = normalize_score(f"{item.get('FTHG')}-{item.get('FTAG')}")
                if score:
                    results.append({**entry, 'actual_score': score, 'period': '90min',
                                    'published_at': datetime.now(timezone.utc).isoformat(),
                                    'source_url': f'{auto_actuals.BASE}{season}/{code}.csv'})
    for day in sorted(api_days, reverse=True)[:7]:
        fixtures = fetch_actual_results(day)
        if not fixtures:
            unavailable.append({'day': day, 'source': 'api_football', 'error': 'empty_or_unavailable'})
        for fixture in fixtures:
            actual = api_actual(fixture)
            if actual:
                results.append({**actual, 'period': '90min', 'published_at': datetime.now(timezone.utc).isoformat(),
                                'source_url': f"{API_FOOTBALL_BASE}/fixtures?id={actual['fixture_id']}"})
    scoreboards = {}
    unresolved = []
    for entry in entries:
        row = entry.get("prediction_snapshot") or {}
        pred = row.get("prediction") or {}
        kickoff = kickoff_time(row)
        league = row.get("league")
        if (not entry.get("strict_forward") or (pred.get("score_scenarios") or {}).get("policy") != POLICY
                or pred.get("is_abstain") or not kickoff
                or not now - timedelta(days=7) <= kickoff <= now - timedelta(minutes=90)
                or match_actual(row, results)):
            continue
        if league not in espn_results.LEAGUES:
            unresolved.append(row)
            continue
        slot = league, kickoff.date().isoformat()
        if slot not in scoreboards:
            try:
                scoreboards[slot] = espn_results.fetch_events(*slot)
            except (OSError, ValueError, KeyError) as exc:
                unavailable.append({"league": league, "day": slot[1], "source": "espn", "error": type(exc).__name__})
                scoreboards[slot] = []
        actual = espn_results.match_result(row, scoreboards[slot], datetime.now(timezone.utc).isoformat())
        if actual:
            results.append(actual)
        else:
            unresolved.append(row)
    if unresolved:
        from scripts.titan007 import completed_results
        extra, errors = completed_results(unresolved)
        results.extend(extra)
        unavailable.extend(errors)
    review = summarize(entries, results, datetime.now(timezone.utc))
    review['source_errors'] = unavailable
    return review
