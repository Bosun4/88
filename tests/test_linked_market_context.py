from datetime import datetime, timezone
import json
from pathlib import Path

from scripts import espn_context as espn
from scripts.linked_markets import compare_quotes, linked_markets, observed_results, prior_quotes
from scripts.research_data import markets, sourced_evidence


def test_history_only_uses_earlier_same_league_and_source_locks():
    now = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
    match = dict(home_team="甲", away_team="乙", league="德甲", match_id="wencai:23", source="wencai",
                 captured_at="2026-12-06T09:00:00Z", kickoff_at="2026-12-06T16:00:00Z",
                 source_url="https://example.org/odds", a7=9.75, a6=8.75, s00=9, a0=9, give_ball=1,
                 hhad_win=1.92, hhad_same=3.7, hhad_lose=2.87, sp_draw=4)
    snapshot = {**match, **{"a"+str(i):12 for i in range(8)}, "kickoff_at":"2026-11-30T20:00:00Z",
                "captured_at":"2026-11-30T10:00:00Z", "match_id":"wencai:1"}
    entry = dict(prediction_snapshot=snapshot, fixture_key='prev', strict_forward=True,
                 entry_sha256='hash', locked_at_utc='2026-11-30T10:01:00Z')
    rows = [entry, entry, {**entry, "fixture_key":"bad", "strict_forward":False},
            {**entry, "fixture_key":"other", "prediction_snapshot":{**snapshot,"source":"different"}}]
    source = dict(period="90min",lock_hash="hash",kickoff=snapshot["kickoff_at"],url="https://example.org/result",
                  actual="5-2",observed_at="2026-12-01T00:00:00Z")
    observations = observed_results([source, {**source,"actual":"0-0","observed_at":"2026-12-07T00:00:00Z"}])
    context = compare_quotes(match, prior_quotes(rows), now, observations)
    seven = context["bands"]["7+"]
    assert (seven["sample_count"], seven["median"], seven["at_or_below"]) == (1,12,0)
    assert seven["observed_groups"]["low"] == dict(n=1,band_hits=1,draws=0,four_plus=1)
    cross = linked_markets(markets(match), 1, context, now)
    assert cross["draw_paths"][0]["result"] == "draw" and cross["draw_paths"][0]["handicap"] == "home_cover"
    assert cross["seven_plus_paths"][0]["score_odds"] is None
    assert cross["seven_plus_paths"][-1]["result"] == "draw"
    assert "previous_league_quotes" not in linked_markets(markets(match),1,context,datetime(2026,11,1,tzinfo=timezone.utc))


def test_espn_prematch_identity_past_form_and_cross_competition_opponent(monkeypatch):
    kickoff = datetime(2099,12,6,16,30,tzinfo=timezone.utc)
    stamp = "2099-12-06T10:00:00Z"
    row = dict(home_team="热刺",away_team="阿森纳", league="英超",kickoff_at=kickoff.isoformat())
    def event(id, date, home, away, status, name, scores=None):
        teams = [{"homeAway":side,"team":{"id":team[0],"displayName":team[1]},
                  "score":{"displayValue": str(scores[i])} if scores else None}
                 for i,(side,team) in enumerate(zip(("home","away"),(home,away)))]
        return {"id":id,"league":{"name":name},"competitions":[{"date":date,
                "competitors":teams,"status":{"type":{"name":status,"completed":status=="STATUS_FULL_TIME"}}}]}
    ars,tot,other=("359","Arsenal"),("367","Tottenham Hotspur"),("86","Real Madrid")
    target=event("1",row["kickoff_at"],tot,ars,"STATUS_SCHEDULED","PL")
    past=event("2","2099-12-02T12:00:00Z",tot,ars,"STATUS_FULL_TIME","PL",(1,1))
    extra=event("3","2099-12-01T12:00:00Z",ars,other,"STATUS_FINAL_AET","Cup",(3,2))
    following=event("4","2099-12-09T20:00:00Z",ars,other,"STATUS_SCHEDULED","UCL")
    proof={"source":"espn","source_url":"https://example.org/schedule","captured_at":stamp}
    assert not espn.fixture_teams(row,[target,target])
    monkeypatch.setattr(espn,"fetch_events",lambda *args:[target])
    monkeypatch.setattr(espn,"read_schedule",lambda team,future:([target,following] if future else [past,extra], proof))
    espn.fill_missing_context([row])
    filtered = sourced_evidence({**row,"analysis_cutoff": stamp})
    assert filtered["next_schedule"]["away"]["opponent"] == "Real Madrid"
    assert filtered["next_schedule"]["away"]["hours_after_kickoff"] == 75.5
    assert "home" not in filtered["next_schedule"]
    assert [r["score"] for r in filtered["recent_form"]["away"]["matches"]] == ["1-1"]
    before = sourced_evidence({**row,"analysis_cutoff":"2099-12-05T00:00:00Z"})
    assert not before["next_schedule"] and not before["recent_form"]


def test_dec06_settlement_matches_first_locks_and_price_examples():
    root = Path(__file__).resolve().parents[1]
    review = json.loads((root/"data/forward_review.json").read_text(encoding="utf8"))
    games = {g["home_team"]:g for g in review["games"] if g["kickoff_at"].startswith("2026-12-06")}
    assert games["尤文图斯"]["actual_score"] == "4-0"
    assert games["热刺"]["primary"] == "1-1" and games["热刺"]["gpt"] == "1-2"
    german=games["埃沃斯堡"]
    assert german["actual_score"] == "5-2"
    seven=german["linked_markets"]["previous_league_quotes"]["bands"]["7+"]
    assert (seven["odds"],seven["median"],seven["sample_count"],seven["at_or_below"]) == (9.75,12,14,4)
