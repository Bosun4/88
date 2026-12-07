"""Comparable price examples from releases actually deployed by the May 1 cutoff."""
import csv
from functools import lru_cache
import math
from pathlib import Path

try:
    from .fixture_identity import parse_time
    from .linked_markets import historical_tail
    from .research_data import handicap_value
except ImportError:
    from fixture_identity import parse_time
    from linked_markets import historical_tail
    from research_data import handicap_value

CUTOFF = "2026-05-01T23:59:59+08:00"
TABLE = Path(__file__).resolve().parents[1] / "assets/history/published-cases-through-2026-05-01.csv"


@lru_cache(maxsize=1)
def archived_cases():
    with TABLE.open(encoding="utf8", newline="") as file:
        return tuple(csv.DictReader(file))


def release_evidence(match, quotes):
    evidence = {"cutoff": CUTOFF, "status": "insufficient_quotes", "cases": [], "observations": []}
    analysis_at = parse_time(match.get("analysis_cutoff"))
    if analysis_at is None or analysis_at < parse_time(CUTOFF):
        evidence["status"] = "outside_archive_period"
        return evidence
    # Historical experience_rules.py G08, G09 and G10, anchored to the last
    # successful release. Expose the observed quotes without its synthetic defaults.
    totals, scores = quotes["total_goals"], quotes["correct_score"]
    for code, price, threshold, label in (
        ("G08", totals.get("0"), 9, "零进球"), ("G09", totals.get("7+"), 15, "七球以上"),
        ("G10", scores.get("0-0"), 8, "零比零")):
        if price is not None and price < threshold:
            evidence["observations"].append({"rule": code, "market": label, "odds": price,
                                             "historical_threshold": threshold})
    # These are price observations. Historic score/rating overrides are not replayed.
    tail = historical_tail(totals)
    evidence["goal_rules"] = {
        "apr19": {"commit": "0736f9d2d76449664b95a70b8bfcb072feb610de", **tail},
        "apr16": {"commit": "62d99e8fe8d3492674e2d533849059ff23883122",
                  "context": "历史提示在强弱悬殊且预期进球大于2.8时举例；以下为报价对照",
                  "four_4_3_to_5_25": 4.3 <= totals["4"] <= 5.25 if "4" in totals else None,
                  "five_6_to_7_5": 6 <= totals["5"] <= 7.5 if "5" in totals else None,
                  "zero_at_most_9_5": totals["0"] <= 9.5 if "0" in totals else None},
        "may01": {"commit": "43492416ef0aaeaf8e84234f83de034233895804",
                  "g08_below_7_5": totals["0"] < 7.5 if "0" in totals else None,
                  "g09_high_tail_low_zero": (totals["7+"] > 30 and totals["0"] < 12)
                  if "7+" in totals and "0" in totals else None,
                  "g10_secondary": (8 <= scores["0-0"] < 10 and totals["0"] < 10)
                  if "0-0" in scores and "0" in totals else None}}
    direction = quotes["result"]
    line = handicap_value(match.get("give_ball"))
    if len(direction) != 3 or line is None or not match.get("league"):
        return evidence
    evidence["status"] = "no_close_prices"
    candidates = []
    for row in archived_cases():
        if row["league"] != match["league"] or int(row["handicap"]) != line:
            continue
        # Require all three prices within a factor of 1.25, then rank by mean log distance.
        gaps = [abs(math.log(direction[k] / float(row[k + "_odds"]))) for k in ("home", "draw", "away")]
        if max(gaps) <= math.log(1.25):
            candidates.append((sum(gaps) / 3, row))
    evidence["comparable_count"] = len(candidates)
    for distance, row in sorted(candidates, key=lambda candidate: candidate[0])[:3]:
        evidence["cases"].append({"day": row["archive_date"], "home": row["home"], "away": row["away"],
                                  "published_score": row["published_score"], "odds": [float(row[k + "_odds"])
                                  for k in ("home", "draw", "away")], "quote_distance": round(distance, 4),
                                  "published_at": row["deployed_utc"], "commit": row["commit"]})
    if evidence["cases"]:
        evidence["status"] = "matched"
    return evidence
