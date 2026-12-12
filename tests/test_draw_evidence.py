from datetime import datetime, timezone

from scripts.draw_evidence import count_rewrite, low_zero, matrix_to_draw, one_one_evidence, rewrite_counts
from scripts.linked_markets import linked_markets
from scripts.research_data import markets
from scripts.review_draws import review


def test_zero_price_boundaries_and_missing_marks():
    assert [low_zero(v) for v in (None, 0, True, 'nan', 9, 10.5, 10.99, 11, 11.01)] == [
        None, None, None, None, True, True, True, False, False]
    cross = linked_markets(markets({'a0':10.5}), None, None, None)
    assert cross['watch_bands'] == ['0']
    assert {r['score'] for r in cross['zero_below_11']['under_2_5_paths']} == {'0-0','1-0','0-1','2-0','0-2','1-1'}
    assert linked_markets(markets({'a0':11}), None, None, None)['watch_bands'] == []


def test_same_venue_scoring_counts_do_not_use_future_cups_as_extra_games():
    day = '2026-12-12T12:00:00Z'
    r = {'venue_side':'away','source':'espn','source_url':'https://example.org/form',
         'fixture_id':'a','kickoff_at':'2026-12-01T12:00:00Z','captured_at':day,
         'goals_for':8,'goals_against':0,'competition':'cup'}
    other = {**r,'fixture_id':'b','kickoff_at':'2026-12-05T18:00:00Z','competition':'league',
             'goals_for':0,'goals_against':1}
    rows = [r,r,other,{**other,'venue_side':'home'}, {**r,'kickoff_at':'2026-11-01T12:00:00Z'},
            {**r,'captured_at':'2026-12-13T12:00:00Z','kickoff_at':'2026-12-10T12:00:00Z'}]
    evidence = one_one_evidence({'away':{'matches':rows}}, day)
    assert evidence['home']['n'] == 0
    assert evidence['away'] == {'n':2,'scored':1,'conceded':1,'by_competition':{
        'cup':{'n':1,'scored':1,'conceded':0},'league':{'n':1,'scored':0,'conceded':1}}}


def test_secondary_cannot_create_or_hide_a_matrix_rewrite():
    case = {'gpt':'1-2','primary':'0-1','selection':'referee_text',
            'secondary_review':{'baseline':'1-1','baseline_selection':'matrix_mode'}}
    change = matrix_to_draw(case)
    assert change['matrix'] == '1-1'
    counts = rewrite_counts()
    for score in ('1-1','1-2','3-0'):
        count_rewrite(counts,change,score)
    assert counts == dict(n=3,direction_gained=1,direction_lost=1,direction_neither=1,exact_gained=1,exact_lost=1)
    assert matrix_to_draw({**case,'primary':'1-1','secondary_review':{'baseline':'1-2','baseline_selection':'gpt'}}) is None


def test_offline_denominators_exclude_late_unknown_and_conflicting_observations():
    when = '2026-12-12T16:00:00Z'
    row = {'source':'wencai','source_url':'https://example.org/prices','kickoff_at':'2026-12-12T12:00:00Z',
           'captured_at':'2026-12-12T10:00:00Z', **{f'a{i}':10.5 for i in range(8)}}
    lock = {'entry_sha256':'first','fixture_key':'k','prediction_snapshot':row,'strict_forward':True,
            'locked_at_utc':'2026-12-12T11:00:00Z','is_abstain':True}
    game = {'lock_hash':'first','kickoff_at':row['kickoff_at'],'source_url':'https://example.org/result',
            'period':'90min','actual_score':'1-0','observed_at':when}
    cutoff = datetime(2026,12,12,17,tzinfo=timezone.utc)
    rows = [game,game,{**game,'period':'extra_time','actual_score':'2-0'},
            {**game,'observed_at':'2026-12-13T00:00:00Z','actual_score':'2-2'}]
    report = review([lock],rows,cutoff)
    groups = report['zero_price_review']
    assert groups['<11'] == groups['=10.5'] == {'n':1,'under_2_5':1,'nil_nil':0}
    assert groups['=9']['n'] == groups['>=11']['n'] == report['matrix_to_draw']['n'] == 0
    assert review([lock],rows+[{**game,'actual_score':'0-0'}],cutoff)['zero_price_review']['<11']['n'] == 0
