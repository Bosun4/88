import csv
from scripts import published_history as history
from scripts.fixture_identity import parse_time

def test_all_history_examples_point_to_prior_successful_deployment():
    with history.TABLE.with_name("releases-through-2026-05-01.csv").open(encoding="utf8") as file:
        releases = list(csv.DictReader(file))
    assert len(releases) == len({r["deploy_job"] for r in releases}) == 954
    assert all(parse_time(r["deployed_utc"]) <= parse_time(history.CUTOFF) for r in releases)
    versions = {(r["commit"],r["deployed_utc"]) for r in releases}
    assert len({s for s,t in versions}) == 947
    cases = history.archived_cases()
    assert len(cases) == len({(r["archive_date"],r["league"],r["home"],r["away"]) for r in cases}) == 2189
    assert all((r["commit"],r["deployed_utc"]) in versions for r in cases)


def test_price_examples_and_historical_signals_respect_cutoff_and_handicap():
    example = history.archived_cases()[0]
    quotes = {"total_goals":{"7+":11}, "correct_score":{}, "result":{
        k:float(example[k+"_odds"]) for k in ("home","draw","away")}}
    match = {"league":example["league"], "give_ball":example["handicap"],
             "analysis_cutoff":"2026-05-01T15:59:58Z"}
    assert history.release_evidence(match,quotes)["cases"] == []
    match["analysis_cutoff"] = "2026-05-02T00:00:00Z"
    evidence = history.release_evidence(match,quotes)
    assert evidence["cases"][0]["quote_distance"] == 0
    assert not any("actual_score" in r for r in evidence["cases"])
    assert evidence["observations"][0]["rule"] == "G09"
    match["give_ball"] = None
    assert history.release_evidence(match,quotes)["status"] == "insufficient_quotes"
