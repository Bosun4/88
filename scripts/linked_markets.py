"""Descriptive comparisons of regulation markets against earlier same-source forward locks."""
from statistics import median
from datetime import timedelta

try:
    from .fixture_identity import kickoff_time, parse_time, fixture_key
    from .metrics_ledger import normalize_score
    from .research_data import markets, handicap_value, valid_url
except ImportError:
    from fixture_identity import kickoff_time, parse_time, fixture_key
    from metrics_ledger import normalize_score
    from research_data import markets, handicap_value, valid_url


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
        if len(totals) == 8:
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


def compare_quotes(match, history, cutoff, observations=None):
    end = min(cutoff, kickoff_time(match) or cutoff)
    prior = [(when, values, digest) for key, source, league, when, values, digest in history
             if key != fixture_key(match) and source == match.get("source") and league == match.get("league")
             and when < end]
    totals = markets(match)["total_goals"]
    fields = {}
    for band in ("7+", "0"):
        if band in totals:
            prices = [values[band] for _, values, _ in prior]
            fields[band] = {"odds": totals[band], "sample_count": len(prices),
                            "median": median(prices) if prices else None,
                            "at_or_below": sum(v <= totals[band] for v in prices)}
            if observations is not None:
                groups, historical = {}, {}
                for _, values, digest in prior:
                    finals = {score for stamp, score in observations.get(digest, ()) if stamp <= end}
                    if len(finals) != 1:
                        continue
                    h, a = map(int, finals.pop().split("-"))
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
    dates = sorted(t.date().isoformat() for t, _, _ in prior)
    return {"as_of": end.isoformat(), "source": match.get("source"), "league": match.get("league"),
            "from": dates[0] if dates else None, "to": dates[-1] if dates else None, "bands": fields}


def linked_markets(quotes, line, comparison, cutoff):
    total, scores, result, handicap = (quotes[k] for k in ("total_goals","correct_score","result","handicap"))
    line = handicap_value(line)
    def scenario(score):
        h, a = map(int, score.split("-"))
        result_key = "home" if h > a else "away" if h < a else "draw"
        handicap_key = None
        if line is not None:
            handicap_key = "home_cover" if h + line > a else "away_cover" if h + line < a else "draw"
        band = str(h+a) if h+a < 7 else "7+"
        return {"score": score, "score_odds": scores.get(score), "total": band, "total_odds": total.get(band),
                "result": result_key, "result_odds": result.get(result_key), "handicap": handicap_key,
                "handicap_odds": handicap.get(handicap_key)}
    cross = {"home_handicap": line, "draw_paths": [scenario(s) for s in ("0-0","1-1","2-2")],
             "seven_plus_paths": [scenario(s) for s in ("5-2","4-3","3-4","2-5","4-4")],
             "seven_to_six_price_ratio": round(total["7+"] / total["6"], 3) if "7+" in total and "6" in total else None}
    cross["historical_tail"] = historical_tail(total)
    cross["price_groups"] = {b:price_group(b, total[b]) for b in ("7+", "0") if b in total}
    cross["watch_bands"] = []
    if len(total) == 8:
        if cross["historical_tail"]["code_matches"]:
            cross["watch_bands"].append("7+")
        if total["0"] <= 9.5:
            cross["watch_bands"].append("0")
    as_of = parse_time((comparison or {}).get("as_of"))
    if as_of and cutoff and as_of <= cutoff:
        cross["previous_league_quotes"] = {**comparison, "bands": {
            k:v for k,v in comparison["bands"].items() if v["odds"] == total.get(k)}}
    return cross
