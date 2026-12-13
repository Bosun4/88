from scripts.fixture_identity import parse_time
from scripts.goal_anchors import classify, summarize_anchors
from scripts.linked_markets import compare_quotes, prior_quotes, verified_observations, linked_markets
from scripts.research_data import markets
from scripts.review_draws import review


CURVE = {'0': 11, '1': 6, '2': 4, '3': 4, '4': 5.25, '5': 8, '6': 13, '7+': 23}
TAIL = {**CURVE, '4': 5.24, '6': 12.99, '7+': 22.99}


def test_strict_prices_and_incomplete_combinations():
    assert classify(CURVE)['combination'] == 'none'
    assert classify(TAIL)['combination'] == '4/6/7+'
    assert classify({**CURVE, '0': '10.99'})['combination'] == '0'
    for bad in (None, False, 'n/a', 1, float('nan'), float('inf')):
        partial = classify({**TAIL, '6': bad})
        assert partial['combination'] is None and partial['missing'] == ['6']
        assert partial['flags'] == {'0': False, '4': True, '6': None, '7+': True}
    assert summarize_anchors([({**TAIL, '1': None}, '2-2')])['n'] == 0


def test_one_curve_one_group_exact_vs_cumulative_and_seven_or_more():
    rows = [(TAIL, s) for s in ('3-1', '3-2', '4-2', '5-2', '4-4')]
    rows += [({**CURVE, '0': 9}, '0-0'), ({**CURVE, '0': 10.5}, '1-1'), (CURVE, '2-1')]
    stats = summarize_anchors(rows)
    assert stats['n'] == sum(c['n'] for c in stats['combinations'].values()) == 8
    assert stats['combinations']['4/6/7+']['n'] == 5
    assert stats['bands']['0']['on'] == dict(n=2, exact=1, range=2)
    assert stats['bands']['4']['on'] == dict(n=5, exact=1, range=5)
    assert stats['bands']['6']['on'] == dict(n=5, exact=1, range=3)
    assert stats['bands']['7+']['on'] == dict(n=5, exact=2, range=2)
    assert all(a['on']['n'] + a['off']['n'] == 8 for a in stats['bands'].values())


def test_cross_midnight_replay_is_deduplicated_and_only_uses_known_regulation_results():
    row = dict(league='德甲', home_team='甲', away_team='乙', source='wencai',
               kickoff_at='2026-12-01T23:30:00Z', captured_at='2026-12-01T21:00:00Z',
               source_url='https://example.org/quote', market_quotes={'total_goals': TAIL})
    lock = dict(locked_at_utc='2026-12-01T22:00:00Z', strict_forward=True, fixture_key='one',
                entry_sha256='first', prediction_snapshot=row)
    locks = [lock, {**lock, 'entry_sha256':'later'}]
    game = dict(kickoff_at='2026-12-02T07:30:00+08:00', observed_at='2026-12-02T01:30:00Z',
                period='90min', lock_hash='first', source_url='https://example.org/result', actual_score='4-4')
    games = [game, game, {**game, 'home_team':'丙', 'actual_score':'2-1'},
             {**game, 'league':'德乙', 'actual_score':'2-1'}, {**game, 'period':'extra_time','actual_score':'5-4'},
             {**game, 'observed_at':'2026-12-03T01:00:00Z', 'actual_score':'2-2'}]
    cutoff = parse_time('2026-12-02T02:00:00Z')
    offline = review(locks, games, cutoff)
    assert offline['anchor_review']['n'] == 1 and offline['published_anchor_samples'] == 0
    assert review(locks,games,cutoff,before=parse_time(row['kickoff_at']))['anchor_review']['n'] == 0
    assert review(locks,games,parse_time('2026-12-03T02:00:00Z'))['anchor_review']['n'] == 0
    future = {**row, 'kickoff_at':'2026-12-02T18:00:00Z'}
    def context(m, at):
        return compare_quotes(m, prior_quotes(locks), at, verified_observations(locks, games))
    prior = context(future, cutoff)
    assert prior['anchor_review'] == offline['anchor_review']
    assert context(future,parse_time('2026-12-02T01:29:59Z'))['anchor_review']['n'] == 0
    assert context({**future,'source':'other'},cutoff)['anchor_review']['n'] == 0
    assert context({**future,'league':'德乙'},cutoff)['anchor_review']['n'] == 0
    assert linked_markets(markets(future),-1,prior,cutoff)['goal_anchors']['combination'] == '4/6/7+'
    assert not prior_quotes([{**lock,'prediction_snapshot':{**row,'quoted_at':row['kickoff_at']}}])
