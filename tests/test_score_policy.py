"""Production panel must not receive result-odds or mathematical score anchors."""
import json
import pytest
from test_panel import future_match
from test_single_pass import predict, row, setup_engine


def market():
    return {**future_match(), 'sp_home': 2.0, 'sp_draw': 4.0, 'sp_away': 4.0,
            'give_ball': -1, 'hhad_win': 3.0, 'hhad_same': 3.0, 'hhad_lose': 3.0,
            'w21': 8, 'l12': 12, 's11': 7, 'a2': 4, 'a3': 5,
            'crs_change': {'w21': -1}, 'ttg_change': {'a3': 1},
            'baseface': '1X2热门主胜', 'expert_intro': '低赔必胜',
            'poisson': {'score': '9-0'}, 'market_implied': {'home_fair_prob': .99}}


def test_panel_evidence_excludes_direction_pricing_and_legacy_hints(monkeypatch):
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    def forbidden(*args):
        raise AssertionError('legacy directional compiler invoked')
    monkeypatch.setattr(predict, '_shin_devig_3way', forbidden)
    evidence = predict.build_evidence_packet(market(), 1)
    text = json.dumps(evidence, ensure_ascii=False)
    for field in ['lottery_market_1x2', 'market_implied', 'dual_market_divergence',
                  'home_fair_prob', '低赔必胜', '"score": "9-0"']:
        assert field not in text
    assert evidence['correct_score_odds']['2-1'] == 8
    assert evidence['market_movements']['correct_score']['w21'] == -1
    assert evidence['handicap']['odds']['home_cover'] == 3


def test_threeway_quotes_are_preserved_without_probability_anchors(monkeypatch):
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    first = market()
    second = {**first, 'sp_home': 4.0, 'sp_away': 2.0}
    a, b = predict.build_evidence_packet(first, 1), predict.build_evidence_packet(second, 1)
    assert a['result_odds'] == {'home': 2.0, 'draw': 4.0, 'away': 4.0}
    assert b['result_odds']['home'] == 4.0
    assert a['market_margin_audit'] == b['market_margin_audit']


def test_margin_distinguishes_overround_from_theoretical_hold_and_missing(monkeypatch):
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    match = {**market(), 'sp_home': 2, 'sp_draw': 3, 'sp_away': 4}
    audit = predict.build_evidence_packet(match, 1)['market_margin_audit']['result_market']
    assert audit['overround_pct'] == pytest.approx(8.3333, abs=.0001)
    assert audit['theoretical_payout_pct'] == pytest.approx(92.3077, abs=.0001)
    assert audit['theoretical_hold_pct'] == pytest.approx(7.6923, abs=.0001)
    partial = predict.build_evidence_packet({**match, 'sp_away': 0}, 1)['market_margin_audit']['result_market']
    assert partial['available'] is False and partial['overround_pct'] is None
    # A partial score list omits 'other' outcomes: no full-market margin claim.
    assert predict.build_evidence_packet(match, 1)['market_margin_audit']['correct_score']['available'] is False


def test_panel_output_does_not_restore_probabilities_or_legacy_score_hints(monkeypatch, tmp_path):
    setup_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    def forbidden(*args):
        raise AssertionError('legacy result-odds tail guard invoked')
    monkeypatch.setattr(predict, 'apply_weak_home_tail_risk_protection', forbidden)
    prompts = []
    async def call(session, name, system, prompt, phase, expected):
        prompts.append(prompt)
        answer = row(expected[0])
        answer['market_risk_audit'] = {'status': 'hypothesis', 'evidence': ['让球与比分分歧'],
                                       'alternative_explanations': ['正常风控'], 'confirmation_needed': ['连续报价']}
        return name, {'predictions': [answer]}, {'ok': True, 'status': 'ok'}
    monkeypatch.setattr(predict, 'async_call_ai_json', call)
    output, _ = predict.run_predictions({'matches': [market()]})
    pred = output[0]['prediction']
    assert pred['final_referee_score'] == '2-1'
    assert pred['predicted_score'] == pred['predicted_label'] == '2-1'
    assert pred['score_scenarios']['matrix_candidate'] == pred['joint_matrix_audit']['matrix_top_scores'][0]['score'] == '1-0'
    assert pred['score_refine_audit']['reason'] == 'matrix_comparison_only'
    assert pred['score_refine_audit']['ai_score'] == '2-1' and pred['team_dna_analysis']
    assert pred['elite_frontend']['recommendation_card']['predicted_score'] == '2-1'
    assert pred['bookmaker_analysis']['risk_level']
    assert pred['direction_probs'] == {'home': None, 'draw': None, 'away': None}
    assert not pred['probabilities_available']
    assert all(candidate['prob'] is None for candidate in pred['top3'])
    assert pred['market_risk_audit']['status'] == 'hypothesis'
    assert not pred.get('all_tail_scores') and not pred.get('bet_recommendation')
    assert pred['market_margin_audit']['result_market']['overround_pct'] == 0
    assert all('lottery_market_1x2' not in p and 'home_fair_prob' not in p for p in prompts)
    assert 'market_risk_audit' in prompts[-1]
    assert all('shortest_quoted_scores' in p and 'low_goal_price_checks' in p for p in prompts)
    paths = {p['score']:p for p in pred['candidate_market_paths']}
    assert '主线' in paths[pred['predicted_score']]['roles']
    assert all('前三候选' in paths[c['score']]['roles'] for c in pred['top3'])


@pytest.mark.parametrize('claim_field', ['reason', 'reading_summary'])
def test_score_output_keeps_source_gate(monkeypatch, tmp_path, claim_field):
    setup_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    async def call(session, name, system, prompt, phase, expected):
        answer = row(expected[0])
        answer.update(reason='报价交叉支持主线', evidence_quality_score=90)
        answer[claim_field] = '官方首发确认因此提升评级' if claim_field == 'reason' else {'context':'官方首发确认因此提升评级'}
        answer['recommendation'] = {'tier': 'A', 'is_recommended': True, 'bet_action': 'main', 'bet_confidence': 85}
        return name, {'predictions': [answer]}, {'ok': True, 'status': 'ok'}
    monkeypatch.setattr(predict, 'async_call_ai_json', call)
    output, top = predict.run_predictions({'matches': [market()]})
    assert output[0]['prediction']['recommend_gate_pass'] is False
    assert top == []


def test_ordered_summary_preserves_referee_without_automatic_mode_override(monkeypatch, tmp_path):
    setup_engine(monkeypatch, tmp_path)
    monkeypatch.setattr(predict, 'AI_RUN_MODE', 'panel')
    received = []
    summaries = {name: {'context': f'{name}：首发未知', 'goal_band': '2至3球；节奏有分歧',
                       'market_alignment': '总球与让球需要交叉核验',
                       'candidate_comparison': '比较1-1、2-1及1-2',
                       'verdict': f'{name}：反击效率是失效条件'}
                 for name in ('market_history', 'context_risk', 'final')}
    async def call(session, name, system, prompt, phase, expected):
        assert name == 'gpt'
        packet = json.loads(prompt.splitlines()[-1])
        name = packet['review_context']['current_role']
        if name == 'final':
            for analyst in ('market_history', 'context_risk'):
                assert packet['analyst_outputs'][analyst]['reading_summary'] == summaries[analyst]
        else:
            assert packet['analyst_outputs'] == {}
        received.append(name)
        answer = row(expected[0])
        answer['reading_summary'] = summaries[name]
        if name == 'final':
            answer.update(predicted_score='1-2', final_direction='away')
        return name, {'predictions': [answer]}, {'ok': True, 'status': 'ok'}
    monkeypatch.setattr(predict, 'async_call_ai_json', call)
    output, _ = predict.run_predictions({'matches': [market()]})
    pred = output[0]['prediction']
    assert pred['reading_summary'] == summaries['final']
    assert pred['phase1_model_outputs']['market_history']['reading_summary'] == summaries['market_history']
    assert pred['predicted_score'] == pred['top3'][0]['score'] == '1-2'
    assert pred['final_ai_score'] == pred['final_referee_score'] == '1-2'
    assert pred['role_reports']['market_history']['report']['predicted_score'] == '2-1'
    assert pred['gpt_score'] == '1-2'
    assert pred['final_direction'] == 'away'
    assert not pred['score_refine_audit']['direction_shift'] and pred['score_scenarios']['matrix_candidate'] == '1-0'
    assert pred['recommendation']['bet_action'] == 'observe'
    assert not pred['recommend_gate_pass']
    assert received == ['market_history', 'context_risk', 'final']


@pytest.mark.parametrize('summary', [None, 'invalid', [], {'context': [], 'goal_band': 3}])
def test_invalid_or_legacy_summary_is_not_reconstructed(summary):
    from score_policy import score_only_row
    answer = {'raw_item': {'reading_summary': summary}, 'reason': '旧版理由', 'predicted_score': '2-1'}
    assert score_only_row(answer)['reading_summary'] == {}


@pytest.mark.parametrize("ai_score,enabled,priced", [
    ("3-0", True, True), ("2-1", False, True), ("1-2", True, False),
    ("1-2", True, True),
])
def test_v30_single_score_authority(monkeypatch, ai_score, enabled, priced):
    # Use the same import path as the production score policy.
    import importlib
    package = predict.__package__
    refine = importlib.import_module(f"{package}.joint_refine" if package else "joint_refine")
    monkeypatch.setattr(refine, "ENABLE", enabled)
    match = market() if priced else {"home_team": "A", "away_team": "B"}
    ai = row(1)
    ai.update(analysis_policy="score-first-v29", predicted_score=ai_score,
              final_direction=predict._score_direction(ai_score))
    ai["recommendation"] = {"tier": "A", "bet_action": "main", "is_recommended": True, "bet_confidence": 75}
    pred = predict.adapt_ai_to_frontend(ai, match)
    assert pred["final_referee_score"] == pred["gpt_score"] == pred["final_ai_score"] == ai_score
    audit = pred["score_refine_audit"]
    assert audit["ai_score"] == ai_score
    if priced:
        matrix = pred["joint_matrix_audit"]["matrix"]
        assert len(matrix) == 8 and all(len(r) == 8 for r in matrix)
        assert sum(map(sum, matrix)) == pytest.approx(1)
    if not (priced and enabled and ai_score == "1-2"):
        assert pred["predicted_score"] == ai_score and not audit["changed"]
    else:
        assert audit["direction_shift"] and pred["recommendation"]["tier"] in {"C","D"}
        assert not pred["recommend_gate_pass"] and not pred["recommendation"]["is_recommended"]
    assert pred["final_direction"] == predict._score_direction(pred["predicted_score"])
    assert pred["top3"][0]["score"] == audit["final_score"]
