"""Descriptive comparisons of regulation markets against earlier same-source forward locks."""
from statistics import median
from datetime import timedelta

try:
    from .score_balance import profile, price_groups, handicap_comparison
    from .goal_anchors import classify, summarize_anchors
    from .draw_evidence import count_zero, zero_counts, low_zero, one_one_evidence, verified_venue_rows, goal_evidence
    from .fixture_identity import kickoff_time, parse_time, fixture_key
    from .metrics_ledger import normalize_score
    from .research_data import SCORES, markets, handicap_value, valid_url, odds
except ImportError:
    from score_balance import profile, price_groups, handicap_comparison
    from goal_anchors import classify, summarize_anchors
    from draw_evidence import count_zero, zero_counts, low_zero, one_one_evidence, verified_venue_rows, goal_evidence
    from fixture_identity import kickoff_time, parse_time, fixture_key
    from metrics_ledger import normalize_score
    from research_data import SCORES, markets, handicap_value, valid_url, odds


def price_group(band, price):
    """Exclusive strata retain both deployed inequalities at the exact boundary."""
    if band == "7+":
        if price < 15:
            return "<15"
        if price < 23:
            return "15≤价<23"
        return "=23" if price == 23 else ">23"
    if price < 7.5:
        return "<7.5"
    if price < 9:
        return "7.5≤价<9"
    if price == 9:
        return "=9"
    return "9<价≤9.5" if price <= 9.5 else ">9.5"


def historical_tail(totals):
    """The Apr 19 code uses <= and its prompt uses < for each of the three quotes."""
    limits = {"5": 8, "6": 13, "7+": 23}
    strict = [k for k, limit in limits.items() if k in totals and totals[k] < limit]
    inclusive = [k for k, limit in limits.items() if k in totals and totals[k] <= limit]
    return {"prices": {k:totals.get(k) for k in limits}, "prompt_matches": strict,
            "code_matches": inclusive, "complete": all(k in totals for k in limits)}


def prior_quotes(entries):
    rows = []
    seen = set()
    for entry in entries:
        row = entry.get("prediction_snapshot") or {}
        key = entry.get("fixture_key")
        captured = parse_time(row.get("captured_at"))
        locked = parse_time(entry.get("locked_at_utc"))
        kickoff = kickoff_time(row)
        if (not key or key in seen or not entry.get("strict_forward") or not captured or not locked
                or not kickoff or not captured <= locked < kickoff or not valid_url(row.get("source_url"))):
            continue
        seen.add(key)
        totals = markets(row)["total_goals"]
        quoted = parse_time(row.get('quoted_at'))
        if len(totals) == 8 and (not row.get('quoted_at') or (quoted and quoted <= captured)):
            rows.append((key, row.get("source"), row.get("league"), kickoff, totals, entry["entry_sha256"]))
    return rows


def observed_results(rows):
    observations = {}
    for row in rows:
        score = normalize_score(row.get("actual_score") or row.get("actual"))
        stamp = parse_time(row.get("observed_at"))
        kickoff = kickoff_time(row) or parse_time(row.get("kickoff"))
        if (row.get("period") == "90min" and score and row.get("lock_hash") and kickoff and stamp
                and stamp >= kickoff + timedelta(minutes=90) and valid_url(row.get("source_url") or row.get("url"))):
            observations.setdefault(row["lock_hash"], []).append((stamp, score))
    return observations


def verified_observations(entries, games):
    """Join older short field names and newer result reports to the same lock."""
    locks = {e['entry_sha256']: e for e in entries if e.get('strict_forward') and e.get('entry_sha256')}
    matched = []
    for g in games:
        entry = locks.get(g.get('lock_hash'))
        if not entry:
            continue
        row = entry['prediction_snapshot']
        if kickoff_time(row) != (kickoff_time(g) or parse_time(g.get('kickoff'))):
            continue
        if any(g.get(k) is not None and g[k] != v for k, v in (
                ('fixture_key', entry['fixture_key']), ('league', row.get('league')),
                ('home_team', row.get('home_team')), ('home', row.get('home_team')),
                ('away_team', row.get('away_team')), ('away', row.get('away_team')))):
            continue
        matched.append(g)
    return observed_results(matched)


def settled_quotes(prior, observations, end):
    for when, values, digest in prior:
        finals = {score for stamp, score in observations.get(digest, ()) if stamp <= end}
        if when < end and len(finals) == 1:
            yield values, finals.pop()


def compare_quotes(match, history, cutoff, observations=None):
    end = min(cutoff, kickoff_time(match) or cutoff)
    prior = [(when, values, digest) for key, source, league, when, values, digest in history
             if key != fixture_key(match) and source == match.get("source") and league == match.get("league")
             and when < end]
    totals = markets(match)["total_goals"]
    fields = {}
    settled = list(settled_quotes(prior, observations, end)) if observations is not None else []
    for band in ("7+", "0"):
        if band in totals:
            prices = [values[band] for _, values, _ in prior]
            fields[band] = {"odds": totals[band], "sample_count": len(prices),
                            "median": median(prices) if prices else None,
                            "at_or_below": sum(v <= totals[band] for v in prices)}
            if observations is not None:
                groups, historical = {}, {}
                zero = zero_counts() if band == "0" else None
                for values, score in settled:
                    h, a = map(int, score.split("-"))
                    if zero is not None:
                        count_zero(zero, values[band], score)
                    low = values[band] < 15 if band == "7+" else values[band] <= 9
                    for table, key in ((groups, "low" if low else "other"),
                                       (historical, price_group(band, values[band]))):
                        counts = table.setdefault(key, {"n":0,"band_hits":0,"draws":0,"four_plus":0})
                        counts["n"] += 1
                        counts["band_hits"] += h+a >= 7 if band == "7+" else h+a == 0
                        counts["draws"] += h == a
                        counts["four_plus"] += h+a >= 4
                fields[band]["observed_groups"] = groups
                fields[band]["historical_price_groups"] = historical
                if zero is not None:
                    fields[band]["zero_price_review"] = zero
    dates = sorted(t.date().isoformat() for t, _, _ in prior)
    context = {"as_of": end.isoformat(), "source": match.get("source"), "league": match.get("league"),
            "from": dates[0] if dates else None, "to": dates[-1] if dates else None, "bands": fields}
    if observations is not None:
        context['anchor_review'] = summarize_anchors(settled)
        context['price_groups_review'] = price_groups(settled)
    return context


def score_path(score, quotes, line):
    """Map one regulation score to the five quoted markets, including feasible half-time results."""
    h, a = map(int, score.split("-"))
    result = "home" if h > a else "away" if h < a else "draw"
    selection = score if score in SCORES else {"home":"胜其他", "draw":"平其他", "away":"负其他"}[result]
    total = str(h + a) if h + a < 7 else "7+"
    line = handicap_value(line)
    handicap = None
    if line is not None:
        handicap = "home_cover" if h + line > a else "away_cover" if h + line < a else "draw"
    ft = {"home":"s", "draw":"p", "away":"f"}[result]
    half_full = quotes.get("half_full_time", {})
    feasible = {ht + ft: half_full.get(ht + ft) for ht, possible in
                (("s", h > 0), ("p", True), ("f", a > 0)) if possible}
    scores = quotes["correct_score"]
    return {"score":score, "score_odds":scores.get(score), "score_selection":selection,
            "selection_odds":scores.get(selection), "result":result, "result_odds":quotes["result"].get(result),
            "total":total, "total_odds":quotes["total_goals"].get(total), "handicap":handicap,
            "handicap_odds":quotes["handicap"].get(handicap), "possible_half_full_time":feasible}


def referee_comparisons(evidence, analysts):
    """Compare each valid analyst's call against directly quoted paths at the same cutoff."""
    quotes = evidence.get('market_quotes') or {}
    totals = quotes.get('total_goals') or {}
    prices = quotes.get('correct_score') or {}
    handicap = evidence.get('handicap')
    line = handicap_value(handicap.get('home_goal_adjustment') if isinstance(handicap, dict) else handicap)
    if not prices or not totals:
        return []
    markets = {key: quotes.get(key) or {} for key in
               ('correct_score', 'result', 'total_goals', 'handicap', 'half_full_time')}
    signals = profile(totals)
    cutoff = parse_time(evidence.get('analysis_cutoff'))
    kickoff = parse_time((evidence.get('identity') or {}).get('kickoff_at'))
    samples = verified_venue_rows(evidence.get('recent_form') or {},
                                  min(cutoff, kickoff) if cutoff and kickoff else cutoff)
    def describe(score):
        path = score_path(score, markets, line)
        path['venue_support'] = goal_evidence(samples, score)
        return path

    compared = {}
    for role, report in analysts.items():
        original = normalize_score(report.get('predicted_score'))
        if not original:
            continue
        if original not in compared:
            compared[original] = {'roles': [], 'original': describe(original), 'alternatives': {}}
        comparison = compared[original]
        comparison['roles'].append(role)
        options = comparison['alternatives']
        def add(score, reason):
            if score == original or score not in SCORES or odds(prices.get(score)) is None:
                return
            if score not in options:
                path = describe(score)
                if odds(path['total_odds']) is None:
                    return
                options[score] = {**path, 'checks': []}
            if reason not in options[score]['checks']:
                options[score]['checks'].append(reason)

        # All reasoned alternatives and risks stay
        # visible even if both analysts started with the same score.
        for field, explanation, tag in [('top3', 'logic', 'second'),
                                        ('risk_score_candidates', 'reason', 'risk')]:
            items = report.get(field)
            for item in items[:3] if isinstance(items, list) else []:
                if not isinstance(item, dict) or not str(item.get(explanation) or '').strip():
                    continue
                score = normalize_score(item.get('score'))
                add(score, role + '_' + tag)
        if len(comparison['roles']) > 1:
            continue

        home, away = map(int, original.split('-'))
        if evidence.get('goal_duel', {}).get('status') == 'ready':
            add(f'{home+1}-{away}', 'home_one_more')
            add(f'{home}-{away+1}', 'away_one_more')
            add(f'{home+1}-{away+1}', 'both_one_more')
            if home and away:
                add(f'{home-1}-{away-1}', 'both_one_less')
        if home:
            add(f'{home-1}-{away}', 'home_one_less')
        if away:
            add(f'{home}-{away-1}', 'away_one_less')
        if line and all(odds(markets['handicap'].get(k)) for k in ('home_cover', 'draw', 'away_cover')):
            add(f'{max(0, -line)}-{max(0, line)}', 'handicap_draw_shutout')
        if home != away and abs(home - away) == 1:
            # A one-goal forecast can fail through a single counter and a shutout.
            add('0-1' if home > away else '1-0', 'reverse_shutout')
        if signals['flags']['0'] or evidence.get('analysis_policy') in ('score-first-v34', 'score-first-v36', 'score-first-v37'):
            add('0-0', 'nil_nil')
        if evidence.get('analysis_policy') in ('score-first-v34', 'score-first-v36', 'score-first-v37'):
            if home:
                add(f'{home-1}-{away+1}', 'same_total_away')
            if away:
                add(f'{home+1}-{away-1}', 'same_total_home')
            if signals['flags']['4'] or signals['flags']['7+']:
                for alternative in ('4-0','3-1','2-2','1-3','0-4'):
                    add(alternative, 'four_goal_split')
        if evidence.get('analysis_policy') in ('score-first-v36', 'score-first-v37') and signals['complete'] and all(
                signals['flags'][key] for key in ('4','5','6','7+')):
            # Compare a runaway win as well as an open game. Never treat these as selections.
            for s in ('5-0','5-1','4-1','3-2','2-3','1-4','1-5','0-5'):
                add(s, 'high_tail_stress')
        if signals['complete'] and all(signals['flags'][key] for key in ('4', '5', '7+')):
            # Keep the same direction. Compare the nearest margin for each
            # higher total, using only explicitly quoted, two-sided scores.
            add(f'{home+1}-{away+1}', 'same_margin_open_game')
            for goals in (4, 5, 6):
                if goals <= home + away:
                    continue
                candidates = []
                for h in range(1, goals):
                    a = goals - h
                    if (h > a) - (h < a) != (home > away) - (home < away):
                        continue
                    score = f'{h}-{a}'
                    price = odds(prices.get(score))
                    if score in SCORES and price:
                        candidates.append((abs(h - a - (home - away)), price, score))
                if candidates:
                    add(min(candidates)[2], 'higher_total')
    return [{**item, 'alternatives': list(item['alternatives'].values())}
            for item in compared.values() if item['alternatives']]


def candidate_market_paths(pred, quotes, line):
    groups = [("主线", [pred.get("predicted_score")]), ("GPT 原判", [pred.get("gpt_score")]),
              ("正式备选", [(pred.get("score_scenarios") or {}).get("challenger")]),
              ("前三候选", pred.get("top3") or []), ("风险比分", pred.get("risk_score_candidates") or [])]
    case = pred.get('score_scenarios') or {}
    groups.append(('让球对照', (case.get('handicap_comparison') or {}).get('paths') or []))
    groups.append(('报价对照', [(case.get('price_balance') or {}).get('candidate')]))
    roles = {}
    for label, candidates in groups:
        for item in candidates:
            score = normalize_score(item.get("score") if isinstance(item, dict) else item)
            if score and label not in roles.setdefault(score, []):
                roles[score].append(label)
    return [{**score_path(score, quotes, line), "roles":labels} for score, labels in roles.items()]


def score_comparison(quotes, line, form, cutoff=None):
    """Historical price and low-draw checks using only the supplied prematch packet."""
    exact = sorted((price, score) for score, price in quotes["correct_score"].items() if score in SCORES)
    # Include every tie at position five.
    shortest = [score for price, score in exact if len(exact) <= 5 or price <= exact[4][0]]
    venues = {}
    for side in ("home", "away"):
        sample = (form.get(side) or {}).get(side) or {}
        if isinstance(sample, dict) and isinstance(sample.get("sample_count"), int) and sample["sample_count"] > 0:
            venues[side] = {k:sample.get(k) for k in ("sample_count", "goals_for", "goals_against")}
    limits = {"0":10, "1":5, "2":3.5}
    prices = quotes["total_goals"]
    samples = one_one_evidence(form, cutoff)
    comparison = handicap_comparison(quotes, line, None, samples)
    return {"exact_scores_quoted":len(exact), "shortest_quoted_scores":shortest,
            **({'handicap_comparison': comparison} if comparison else {}),
            "low_goal_price_checks":{k:prices[k] <= limit if k in prices else None for k,limit in limits.items()},
            "venue_form_last_30_days":venues,
            "zero_below_11":low_zero(prices.get("0")),
            "one_one_evidence":samples,
            "zero_zero_path":score_path("0-0", quotes, line)}


def linked_markets(quotes, line, comparison, cutoff):
    total = quotes["total_goals"]
    line = handicap_value(line)
    cross = {"home_handicap": line, "draw_paths": [score_path(s, quotes, line) for s in ("0-0","1-1","2-2")],
             "seven_plus_paths": [score_path(s, quotes, line) for s in ("5-2","4-3","3-4","2-5","4-4")],
             "seven_to_six_price_ratio": round(total["7+"] / total["6"], 3) if "7+" in total and "6" in total else None}
    cross['goal_anchors'] = classify(total)
    cross['price_profile'] = profile(total)
    cross["historical_tail"] = historical_tail(total)
    cross["price_groups"] = {b:price_group(b, total[b]) for b in ("7+", "0") if b in total}
    cross["watch_bands"] = []
    if len(total) == 8:
        if cross["historical_tail"]["code_matches"]:
            cross["watch_bands"].append("7+")
    if low_zero(total.get("0")):
        cross["watch_bands"].append("0")
        cross["zero_below_11"] = {"price": total["0"], "under_2_5_paths": [
            score_path(s, quotes, line) for s in ("0-0", "1-0", "0-1", "1-1", "2-0", "0-2")]}
    as_of = parse_time((comparison or {}).get("as_of"))
    if as_of and cutoff and as_of <= cutoff:
        cross["previous_league_quotes"] = {**comparison, "bands": {
            k:v for k,v in comparison["bands"].items() if v["odds"] == total.get(k)}}
        review = comparison.get('league_review')
        if review and review['combination'] != cross['goal_anchors']['combination']:
            cross['previous_league_quotes']['league_review'] = {**review, 'combination': None,
                                                               'same_combination': None}
    return cross
