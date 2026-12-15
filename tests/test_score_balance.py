from copy import deepcopy

import pytest

from forward_ledger.scenarios import summarize
from scripts import score_balance as b
from scripts.fixture_identity import fixture_key, parse_time
from scripts.league_patterns import compare_league
from scripts.replay_balance import replay
from scripts.secondary_score import register_comparison
from test_score_policy import market
from test_single_pass import predict


TOTALS = {'0': 9, '1': 4.5, '2': 3.4, '3': 4, '4': 7, '5': 15, '6': 25, '7+': 40}
FOUR = {**TOTALS, '0': 18, '4': 4.3, '5': 11}
HIGH = {**FOUR, '5': 6.7, '6': 10.5, '7+': 13.5}
AS_OF = '2026-12-01T12:00:00Z'
END = parse_time('2026-12-02T01:00:00Z')


def quotes(totals=TOTALS, home=1.4, away=6):
    return {'result': {'home': home, 'away': away, 'draw': 3.5}, 'total_goals': dict(totals),
            'correct_score': {f'{h}-{a}': 9 for h in range(6) for a in range(6)}}


def fixture(totals=TOTALS):
    p = {'predicted_score': '2-1', 'gpt_score': '2-1', 'analysis_cutoff': AS_OF,
         'risk_score_candidates': [{'score': '0-0', 'reason': '双方哑火'}],
         'recommendation_tier': 'A', 'recommendation': {'tier': 'A', 'is_recommended': True},
         'top3': [{'score': s, 'logic': '依据'} for s in ('2-1', '1-1', '2-0')],
         'score_scenarios': {'policy': 'joint-refine-v30', 'selection': 'gpt', 'gpt': '2-1',
                             'primary': '2-1', 'challenger': {'score': '0-0', 'reviewed': True}}}
    return {'source': 'sample', 'source_url': 'https://example.org/odds', 'league': '法乙',
            'home_team': '甲', 'away_team': '乙', 'market_quotes': quotes(totals), 'prediction': p,
            'kickoff_at': '2026-12-01T18:00:00Z', 'captured_at': '2026-12-01T11:59:00Z'}


def locked(row):
    entry = {'entry_sha256': 'digest', 'strict_forward': True, 'prediction_snapshot': row,
             'fixture_key': fixture_key(row), 'locked_at_utc': '2026-12-01T12:10:00Z'}
    game = {k: row[k] for k in ('league', 'home_team', 'away_team', 'kickoff_at')}
    game.update(actual_score='0-0', source_url='https://example.org/final', period='90min',
                observed_at='2026-12-01T21:00:00Z', lock_hash='digest', fixture_key=entry['fixture_key'])
    return entry, game


def history(key='0-0'):
    counts = dict(samples=35, gained=9, lost=0, direction_gained=12, direction_lost=2)
    return {'scope': 'strict_forward', 'policy': 'joint-refine-v30', 'as_of': AS_OF,
            'balance_settlement': {'version': b.VERSION, 'by_score': {key: counts}, 'counts': {'low': counts}}}


def test_price_cutoffs_are_strict_and_windows_are_inclusive():
    p = b.profile({**TOTALS, **b.THRESHOLDS})
    assert p['complete'] and set(p['flags'].values()) == {False} and p['tail'] == 'ge23'
    assert b.profile({'7+': 13})['tail'] == '13to23'
    assert b.profile({'7+': 12.99})['tail'] == 'lt13'
    for key, (left, right) in b.WINDOWS.items():
        assert [b.profile({key: v})['zones'][key] for v in (left-.01, left, right, right+.01)] == [
            'below', 'near', 'near', 'above']
    assert b.profile({'4': float('nan'), '5': True})['flags']['5'] is None
    assert b.propose(quotes({**TOTALS, '6': None}), '2-1') is None
    assert b.propose(quotes({**TOTALS, '4': 5}), '2-1') is None
    assert b.propose({**quotes(), 'correct_score': {}}, '2-1') is None


def test_exact_goal_counts_do_not_include_the_whole_tail():
    groups = b.price_groups([(HIGH, s) for s in ('2-2', '3-2', '4-2', '5-3')] + [({'4': 4.3}, '2-2')])
    four = groups['4']['near']
    assert (four['n'], four['exact'], four['four_plus'], four['five_plus']) == (4, 1, 4, 3)
    assert groups['6']['on']['exact'] == 1
    assert groups['7+']['13to23']['five_six'] == 2 and groups['7+']['13to23']['exact'] == 1


def test_shape_venue_mirroring_and_no_artificial_favorite_on_ties():
    assert b.propose(quotes(FOUR, 2, 3), '2-1')['score'] == '2-2'
    assert b.propose(quotes(FOUR, 2, 2), '2-1')['score'] == '2-2'
    assert b.propose(quotes(FOUR), '2-1')['score'] == '3-1'
    assert b.propose(quotes(FOUR, 6, 1.4), '2-1')['score'] == '1-3'
    assert b.propose(quotes(FOUR), '3-1')['score'] == '4-0'
    assert b.propose(quotes(FOUR), '2-1', {'away': {'n': 2, 'scored': 0}})['score'] == '4-0'
    assert b.propose(quotes(FOUR, None, 1.4), '1-2') is None
    both = {side: {'n': 2, 'scored': 1, 'conceded': 1} for side in ('home', 'away')}
    assert b.propose(quotes(), '2-1', both)['score'] == '1-1'
    assert b.propose(quotes(), '1-1', both)['score'] == '0-0'
    assert b.propose(quotes({**HIGH, '7+': 12}, 2, 2), '1-1', both)['score'] == '3-3'


def test_separate_five_window_and_tail_paths_with_a_fixed_margin():
    assert b.propose(quotes(HIGH), '2-1')['score'] == '3-2'
    assert b.propose(quotes(HIGH, 6, 1.4), '1-2')['score'] == '2-3'
    assert b.propose(quotes({**HIGH, '7+': 23}), '2-1')['route'] == 'four'
    assert b.propose(quotes({**HIGH, '5': 10}), '2-1')['route'] == 'four'
    five = {**HIGH, '5': 8.75, '6': 13, '7+': 22}
    assert b.propose(quotes(five), '2-0')['score'] == '4-1'
    assert b.propose(quotes({**five, '7+': 23}), '2-0', league_stats={'n': 10, 'four_plus': 5})['route'] == 'five_six'
    assert b.propose(quotes({**five, '7+': 23}), '2-0', league_stats={'n': 9, 'four_plus': 5})['route'] == 'four'


@pytest.mark.parametrize('totals,after', [(TOTALS, ['2-1', '1-1', '0-0']), (FOUR, ['2-1', '1-1', '2-0']),
                                          (HIGH, ['2-1', '1-1', '2-0'])])
def test_ranking_changes_only_the_last_slot_and_is_idempotent(totals, after):
    row = fixture(totals)
    p = row['prediction']
    b.apply_balance(p, row['market_quotes'], row)
    assert b.ranked_scores(p['top3']) == after
    assert p['score_scenarios']['price_balance']['after'] == after
    old = deepcopy(p)
    b.apply_balance(p, row['market_quotes'], row)
    assert old == p
    assert b.rerank(['2-1', '0-0'], {'score': '0-0'}) == ['2-1', '0-0']


@pytest.mark.parametrize('patch', [{'quoted_at': AS_OF}, {'captured_at': '2026-12-01T12:00:01Z'},
                                   {'kickoff_at': AS_OF}, {'source_url': 'bad'}])
def test_reject_bad_quote_provenance_and_started_matches(patch):
    row = {**fixture(), **patch}
    assert b.make_audit(row['prediction'], row['market_quotes'], row) is None


@pytest.mark.parametrize('feedback', [history('1-1'), {**history(), 'scope': 'replay'},
    {**history(), 'as_of': '2026-12-01T12:00:01Z'}, {**history(), 'policy': 'older'},
    {**history(), 'balance_settlement': {**history()['balance_settlement'], 'version': 'v0'}}])
def test_only_prior_matching_score_groups_can_promote(feedback):
    row = {**fixture(), 'forward_score_review': feedback}
    p = row['prediction']
    b.apply_balance(p, row['market_quotes'], row)
    assert p['predicted_score'] == '2-1' and not p['score_scenarios']['price_balance']['promoted']


def test_gate_requires_matched_pairs_and_direction_protection():
    samples = history()['balance_settlement']['by_score']['0-0']
    assert b.can_promote(samples)
    for patch in ({'samples': 29}, {'lost': 3}, {'direction_lost': 13}, {'gained': 36}, {'lost': False}):
        assert not b.can_promote({**samples, **patch})


def test_live_promotion_and_forward_settlement_are_attributed_once():
    row = {**fixture(), 'forward_score_review': history()}
    p = row['prediction']
    register_comparison(p, row['market_quotes'], history())
    b.apply_balance(p, row['market_quotes'], row)
    assert p['predicted_score'] == '0-0' and p['final_direction'] == 'draw'
    assert not p['risk_score_candidates'] and not p['score_scenarios']['challenger']
    assert not p['recommend_gate_pass'] and p['recommendation_tier'] == 'C'
    entry, game = locked(row)
    actual = {**game, 'published_at': game['observed_at']}
    report = summarize([entry, entry], [actual, actual], END)
    assert report['secondary_comparison']['locked_decisions']['promoted'] == 0
    assert report['balance_settlement']['by_score']['0-0']['promotion_gained'] == 1
    assert report['balance_settlement']['by_score']['1-1']['samples'] == 0
    assert report['balance_settlement']['published_n'] == 1
    p['score_scenarios']['price_balance']['candidate']['quoted_odds'] = 91
    assert summarize([entry], [actual], END)['balance_settlement']['published_n'] == 0


def test_replay_duplicate_conflict_version_and_no_op_forward_lock_are_disjoint():
    row = fixture()
    entry, game = locked(row)
    counts = replay([entry, entry], [game, game], END)['counts']
    assert counts['settled'] == counts['baseline_n'] == counts['gained'] == 1
    assert replay([entry], [game, {**game, 'actual_score': '0-1'}], END)['counts']['settled'] == 0
    assert replay([entry], [game], parse_time('2026-12-01T20:00:00Z'))['counts']['settled'] == 0
    p = row['prediction']
    p['score_scenarios']['policy'] = 'old'
    counts = replay([entry], [game], END)['counts']
    assert counts['baseline_n'] == 0 and counts['settled'] == 1
    p['score_scenarios']['policy'] = 'joint-refine-v30'
    row['market_quotes'] = quotes({**TOTALS, '0': 12})
    b.apply_balance(p, row['market_quotes'], row)
    assert p['score_scenarios']['price_balance']['candidate'] is None
    report = replay([entry], [game], END)
    assert report['counts']['published_n'] == 1 and report['counts']['baseline_n'] == 0
    assert not any(group['samples'] for group in report['published'].values())


def test_big_five_does_not_absorb_dutch_or_french_second_tier_matches():
    rows = [(name, 'src', name, 'none', {'n': 1}) for name in ('德甲', '西甲', '荷甲', '法乙')]
    assert compare_league(rows, 'src', '德甲')['peers']['n'] == 1
    for name in ('法乙', '荷甲'):
        profile = compare_league(rows, 'src', name)
        assert profile['local']['n'] == 1 and profile['peers']['n'] == 2 and len(profile['peer_leagues']) == 5


def test_real_adapter_syncs_ranked_prices_and_retains_the_original_referee():
    row = fixture()
    answer = row.pop('prediction')
    answer.update(analysis_policy='score-first-v30', match=1, final_direction='home', reason='原判2-1',
                  predicted_score='2-0', top3=[{'score': s, 'logic': '依据'} for s in ('2-0', '1-1', '2-1')],
                  recommendation={'tier': 'D', 'is_recommended': False, 'bet_action': 'observe'})
    match = {**market(), **row, 'analysis_cutoff': AS_OF, 'forward_score_review': history()}
    pred = predict.adapt_ai_to_frontend(answer, match)
    assert pred['gpt_score'] == pred['final_referee_score'] == '2-0'
    assert pred['predicted_score'] == pred['elite_frontend']['recommendation_card']['predicted_score'] == '0-0'
    assert pred['top_score_candidates'][0] == ('0-0', None)
    assert next(i['score'] for i in pred['candidate_market_paths'] if '主线' in i['roles']) == '0-0'
    assert pred['expected_total_goals'] == 0 and pred['result'] == '平局' and not pred['recommend_gate_pass']
