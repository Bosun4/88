# -*- coding: utf-8 -*-
"""
v27 GPT-only production boundary, with offline legacy compatibility utilities.

run_predictions -> score_policy.build_evidence -> panel.run_panel ->
score_policy.adapt_prediction -> prematch publication gate.
Only GPT_API_URL / GPT_API_KEY / GPT_MODEL configure model access.
AI_RUN_MODE must be panel. Two isolated roles and one referee, no retries.
Legacy prompt/score helpers remain for historical regression coverage;
they are not reachable through the production runner. Mock is engineering
validation only, never evidence of model quality or real prematch performance.

v26 SCORE_SELECTOR_V2集成: 解决"全是2-1"问题
新增智能比分选择引擎，基于场景识别（碾压/大球/防守/均势）动态选择比分
"""

from __future__ import annotations

import asyncio
import copy
import sys
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# v27新增：导入所有新模块
try:
    from .score_selector_v2 import select_final_score_v2, MatchContext
    SCORE_SELECTOR_V2_ENABLED = True
except ImportError:
    try:
        from score_selector_v2 import select_final_score_v2, MatchContext
        SCORE_SELECTOR_V2_ENABLED = True
    except ImportError:
        SCORE_SELECTOR_V2_ENABLED = False
        print("  [WARNING] score_selector_v2 未找到，将使用旧的比分选择逻辑")

# v27新增：球队风格DNA
try:
    from .team_style_dna import (
        get_team_dna, analyze_match_dna, calculate_dna_confidence, live_dna,
        get_league_dna, TEAM_STYLE_DNA
    )
    TEAM_DNA_ENABLED = True
except ImportError:
    try:
        from team_style_dna import (
            get_team_dna, analyze_match_dna, calculate_dna_confidence, live_dna,
            get_league_dna, TEAM_STYLE_DNA
        )
        TEAM_DNA_ENABLED = True
    except ImportError:
        TEAM_DNA_ENABLED = False
        print("  [WARNING] team_style_dna 未找到，将不使用球队DNA")

# v27新增：庄家赔率逆向分析
try:
    from .bookmaker_reverse import reverse_engineer_odds, apply_bookmaker_adjustment
    BOOKMAKER_REVERSE_ENABLED = True
except ImportError:
    try:
        from bookmaker_reverse import reverse_engineer_odds, apply_bookmaker_adjustment
        BOOKMAKER_REVERSE_ENABLED = True
    except ImportError:
        BOOKMAKER_REVERSE_ENABLED = False
        print("  [WARNING] bookmaker_reverse 未找到，将不使用庄家逆向分析")

# v27新增：顶级前端数据生成
try:
    from .elite_frontend import enhance_prediction_with_elite_frontend
    ELITE_FRONTEND_ENABLED = True
except ImportError:
    try:
        from elite_frontend import enhance_prediction_with_elite_frontend
        ELITE_FRONTEND_ENABLED = True
    except ImportError:
        ELITE_FRONTEND_ENABLED = False
        print("  [WARNING] elite_frontend 未找到，将不生成顶级前端数据")

try:
    from confidence_calibration import get_calibrator, tier_guard as _conf_tier_guard
except Exception:  # pragma: no cover
    get_calibrator = None
    _conf_tier_guard = None

try:
    import aiohttp
except Exception:  # pragma: no cover
    aiohttp = None

try:
    import structlog
    logger = structlog.get_logger()
except Exception:  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)

# Re-export the established API for both package and script entry points.
if __package__:
    from .ai_panel import (
        FAMILY_DEBATE_ROLES, GEMINI_FINAL_AUDIT_ADDENDUM, GROK_WEBMAX_EXTERNAL_INTELLIGENCE_ADDENDUM,
        PHASE1_ROLE_SPLIT_ADDENDUM, RECOMMENDATION_COMPONENT_SCHEMA, _abstain_ai_prediction,
        _apply_consistency_repairs, _canonical_output_schema_text, _chunk_evidence,
        _family_debate_roster_text, _make_run_id, _phase1_consensus_fallback, _phase1_system,
        _run_ai_native_web_impl, _run_chunk_with_watchdog, _run_one_chunk, _save_snapshot,
        _short_prediction_for_prompt, _web_research_instruction, build_consistency_judge_prompt,
        build_critic_prompt, build_fallback_referee_prompt, build_family_debate_referee_prompt,
        build_gemini_final_prompt, build_phase1_prompt, require_panel_mode, run_ai_native_web,
    )
    from .ai_response import (
        _balanced_fragments, _copy_external_fact_fields_from_item,
        _copy_full_spectrum_audit_fields_from_item, _extract_json_lines_from_prompt,
        _extract_response_text, _extract_sse_response_text, _json_loads_best_effort_object,
        _match_index_from_item, _mock_ai_response, _mock_score_from_anchors,
        _normalize_base_predictions, _normalize_recommendation, _normalize_web_research, _preclean_text,
        _protocol_enforce_prediction, _repair_truncated_json, _single_pass_sse_payload,
        _strict_response_json, _trim_to_parseable_prefix, _unwrap_predictions, normalize_ai_predictions,
        parse_critic_reports, parse_repairs,
    )
    from .ai_transport import (
        _chat_url, _clean_env_key, _clean_env_url, _endpoint_candidates_for_ai, _is_retryable_ai_status,
        _model_for, _save_debug_dump, _update_call_status, async_call_ai_json,
        async_call_ai_json_with_retry, debug_ai_config, get_key_for_ai, get_url_for_ai,
        transport_failure,
    )
    from .evidence_builder import (
        ADJACENT_AUDIT_MAP, BIG_GOAL_CLUSTER, BIG_GOAL_CLUSTER_STR, BIG_GOAL_PRIMARY,
        BIG_GOAL_PRIMARY_STR, SCORE_CLUSTERS, _MID_TAIL_HANDICAP_MIN, _MID_TAIL_ODDS_MAX,
        _MID_TAIL_SCORE_KEYS_AWAY, _MID_TAIL_SCORE_KEYS_HOME, _TAIL_HANDICAP_MIN, _TAIL_ODDS_MAX,
        _TAIL_SCORE_KEYS_AWAY, _TAIL_SCORE_KEYS_HOME, _base_evidence_packet, _cross_anchor_questions,
        _derived_tail_scores_all, _devig_3way, _half_full_facts, _handicap_anchor_facts,
        _handicap_score_shape_templates, _league_style_anchor_facts, _movement_label,
        _parse_handicap_value, _rank_rows_by_odds, _safe_pct_from_odds, _score_anchor_facts,
        _score_market_facts, _shin_devig_3way, _total_goal_anchor_facts, _total_goal_market_facts,
        build_enhanced_market_modules, build_evidence_packet, compile_1x2_facts, compile_crs_rows,
        compile_hftf_facts, compile_hhad_facts, compile_league_volatility_profile,
        compile_packet_context_facts, compile_public_vote_facts, compile_score_cluster_diagnostics,
        compile_sharp_money_facts, compile_ttg_facts, derive_market_goal_curve, derive_mid_tail_risk,
        derive_ou_head, derive_tail_risk, get_market_odds_for_score, normalize_match_v203,
    )
    from .gates import (
        BET_RECO_BUDGET, BET_RECO_DISCLAIMER, BET_RECO_MIN_STAKE, BET_RECO_NO_BET_ACTIONS,
        BET_RECO_STAKE_STEP, CONTRARIAN_MARKET_TERMS, DEEP_FAVORITE_LOOSE_EURO_GUARD_REASON,
        LEAGUE_DNA_PROFILES, MARKET_SOURCE_TERMS, NON_MINNOW_AWAY_ODDS_MAX, PREMATCH_V2_VERSION,
        TAIL_RISK_DOWNGRADE_REASON, TAIL_RISK_PROTECTION_SCORES, TWO_ONE_NO_BET_REASON,
        UPSET_CORRIDOR_HOME_PROB_MAX, _FRESH_TOKENS, _STALE_TOKENS, _UPSET_ODDS_SIGNAL_MAX,
        _UPSET_SCORE_KEYS, _add_unique_tail_flags, _all_external_facts_stale, _allocate_budget,
        _append_risk_candidate, _apply_bet_recommendation_gate, _apply_contrarian_market_claim_gate,
        _apply_direction_candidate_consistency_gate, _apply_external_fact_source_gate,
        _apply_friendly_reading_prior_gate, _apply_low_confidence_draw_guard,
        _bet_combo_expected_return, _bet_goal_band_main, _bet_p_model_for_score, _bet_round_stake,
        _bet_score_zh, _build_bet_candidates, _candidate_score_prob, _cap_recommendation_tier,
        _cap_to_c_observe, _cap_to_observe, _collect_score_candidates_for_gate,
        _contains_tail_risk_signal, _context_text_for_gate, _deep_favorite_guard_side,
        _deep_favorite_loose_euro_guard_trigger, _direction_probability_for, _draw_cluster_present,
        _external_context_text, _extract_market_odds, _extract_prob_map_0_100,
        _has_confirmed_web_or_lineup, _has_unresolved_source_conflict, _has_valid_market_source,
        _is_friendly_context, _league_dna_profile, _listify_strs, _match_context_flags,
        _max_direction_probability, _money_flow_state, _normalize_external_evidence_quality,
        _normalize_risk_score_candidates, _raw_btts_yes_signal, _source_quality_floor_and_cap,
        _structured_confirmation_bonus, _sync_gate_with_bet_action, _tier_cap_value,
        _v2_candidate_score_prob, _valid_external_source_count, _weak_home_win_context,
        apply_deep_favorite_loose_euro_guard, apply_pre_match_factor_v2_gate,
        apply_two_one_home_hard_no_bet_gate, apply_weak_home_tail_risk_protection,
        assign_selection_layer, detect_non_minnow_upset_corridor, extract_structured_prematch_factors,
        protocol_downgrade_recommendation_only, finalize_gate_trace, record_gate,
    )
    from .legacy_adapter import (
        _abstain_prediction, _adapt_legacy_prediction, _analysis_from_phase1,
        _apply_lopsided_consolation_goal_gate, _apply_score_selector_v2, _compute_model_consensus,
        _direction_pct_display, _goal_range_from_score, _legacy_model_analysis, _legacy_model_score,
        _merge_abstain_analysis, _score_shape_selector,
    )
    from .prediction_utils import (
        ALL_SCORE_OTHERS, BETTABLE_ACTIONS, BIG_GOAL_SLOPE_THRESHOLD, BIG_GOAL_TAIL_A6_MAX,
        BIG_GOAL_TAIL_A7_MAX, CRS_FULL_MAP, EXTERNAL_FACT_CONTEXT_TERMS, EXTERNAL_FACT_FIELDS,
        FULL_SPECTRUM_AUDIT_FIELDS, HFTF_MAP, LEAGUE_STYLE_RESEARCH_HINTS, PROMPT_STRIP_KEYS,
        SCORE_OTHERS_AWAY, SCORE_OTHERS_DRAW, SCORE_OTHERS_HOME, STANDARD_TOTAL_GOAL_ODDS, VALID_DIRS,
        _SCORE_RE, _as_dict, _as_list, _clip, _dir_from_any, _direction_cn, _ensure_dir, _exists, _f,
        _hash_obj, _i, _json_compact, _mask_key, _min_tier_ok, _normalize_direction_probs,
        _normalize_score_text, _normalize_top3, _now_ts, _parse_score, _prob_to_float, _safe_json_line,
        _score_btts, _score_direction, _score_display_label, _score_from_candidate, _score_goal_band,
        _score_total, _short_hash, _strip_output_fields, _tier_rank,
    )
else:
    from ai_panel import (
        FAMILY_DEBATE_ROLES, GEMINI_FINAL_AUDIT_ADDENDUM, GROK_WEBMAX_EXTERNAL_INTELLIGENCE_ADDENDUM,
        PHASE1_ROLE_SPLIT_ADDENDUM, RECOMMENDATION_COMPONENT_SCHEMA, _abstain_ai_prediction,
        _apply_consistency_repairs, _canonical_output_schema_text, _chunk_evidence,
        _family_debate_roster_text, _make_run_id, _phase1_consensus_fallback, _phase1_system,
        _run_ai_native_web_impl, _run_chunk_with_watchdog, _run_one_chunk, _save_snapshot,
        _short_prediction_for_prompt, _web_research_instruction, build_consistency_judge_prompt,
        build_critic_prompt, build_fallback_referee_prompt, build_family_debate_referee_prompt,
        build_gemini_final_prompt, build_phase1_prompt, require_panel_mode, run_ai_native_web,
    )
    from ai_response import (
        _balanced_fragments, _copy_external_fact_fields_from_item,
        _copy_full_spectrum_audit_fields_from_item, _extract_json_lines_from_prompt,
        _extract_response_text, _extract_sse_response_text, _json_loads_best_effort_object,
        _match_index_from_item, _mock_ai_response, _mock_score_from_anchors,
        _normalize_base_predictions, _normalize_recommendation, _normalize_web_research, _preclean_text,
        _protocol_enforce_prediction, _repair_truncated_json, _single_pass_sse_payload,
        _strict_response_json, _trim_to_parseable_prefix, _unwrap_predictions, normalize_ai_predictions,
        parse_critic_reports, parse_repairs,
    )
    from ai_transport import (
        _chat_url, _clean_env_key, _clean_env_url, _endpoint_candidates_for_ai, _is_retryable_ai_status,
        _model_for, _save_debug_dump, _update_call_status, async_call_ai_json,
        async_call_ai_json_with_retry, debug_ai_config, get_key_for_ai, get_url_for_ai,
        transport_failure,
    )
    from evidence_builder import (
        ADJACENT_AUDIT_MAP, BIG_GOAL_CLUSTER, BIG_GOAL_CLUSTER_STR, BIG_GOAL_PRIMARY,
        BIG_GOAL_PRIMARY_STR, SCORE_CLUSTERS, _MID_TAIL_HANDICAP_MIN, _MID_TAIL_ODDS_MAX,
        _MID_TAIL_SCORE_KEYS_AWAY, _MID_TAIL_SCORE_KEYS_HOME, _TAIL_HANDICAP_MIN, _TAIL_ODDS_MAX,
        _TAIL_SCORE_KEYS_AWAY, _TAIL_SCORE_KEYS_HOME, _base_evidence_packet, _cross_anchor_questions,
        _derived_tail_scores_all, _devig_3way, _half_full_facts, _handicap_anchor_facts,
        _handicap_score_shape_templates, _league_style_anchor_facts, _movement_label,
        _parse_handicap_value, _rank_rows_by_odds, _safe_pct_from_odds, _score_anchor_facts,
        _score_market_facts, _shin_devig_3way, _total_goal_anchor_facts, _total_goal_market_facts,
        build_enhanced_market_modules, build_evidence_packet, compile_1x2_facts, compile_crs_rows,
        compile_hftf_facts, compile_hhad_facts, compile_league_volatility_profile,
        compile_packet_context_facts, compile_public_vote_facts, compile_score_cluster_diagnostics,
        compile_sharp_money_facts, compile_ttg_facts, derive_market_goal_curve, derive_mid_tail_risk,
        derive_ou_head, derive_tail_risk, get_market_odds_for_score, normalize_match_v203,
    )
    from gates import (
        BET_RECO_BUDGET, BET_RECO_DISCLAIMER, BET_RECO_MIN_STAKE, BET_RECO_NO_BET_ACTIONS,
        BET_RECO_STAKE_STEP, CONTRARIAN_MARKET_TERMS, DEEP_FAVORITE_LOOSE_EURO_GUARD_REASON,
        LEAGUE_DNA_PROFILES, MARKET_SOURCE_TERMS, NON_MINNOW_AWAY_ODDS_MAX, PREMATCH_V2_VERSION,
        TAIL_RISK_DOWNGRADE_REASON, TAIL_RISK_PROTECTION_SCORES, TWO_ONE_NO_BET_REASON,
        UPSET_CORRIDOR_HOME_PROB_MAX, _FRESH_TOKENS, _STALE_TOKENS, _UPSET_ODDS_SIGNAL_MAX,
        _UPSET_SCORE_KEYS, _add_unique_tail_flags, _all_external_facts_stale, _allocate_budget,
        _append_risk_candidate, _apply_bet_recommendation_gate, _apply_contrarian_market_claim_gate,
        _apply_direction_candidate_consistency_gate, _apply_external_fact_source_gate,
        _apply_friendly_reading_prior_gate, _apply_low_confidence_draw_guard,
        _bet_combo_expected_return, _bet_goal_band_main, _bet_p_model_for_score, _bet_round_stake,
        _bet_score_zh, _build_bet_candidates, _candidate_score_prob, _cap_recommendation_tier,
        _cap_to_c_observe, _cap_to_observe, _collect_score_candidates_for_gate,
        _contains_tail_risk_signal, _context_text_for_gate, _deep_favorite_guard_side,
        _deep_favorite_loose_euro_guard_trigger, _direction_probability_for, _draw_cluster_present,
        _external_context_text, _extract_market_odds, _extract_prob_map_0_100,
        _has_confirmed_web_or_lineup, _has_unresolved_source_conflict, _has_valid_market_source,
        _is_friendly_context, _league_dna_profile, _listify_strs, _match_context_flags,
        _max_direction_probability, _money_flow_state, _normalize_external_evidence_quality,
        _normalize_risk_score_candidates, _raw_btts_yes_signal, _source_quality_floor_and_cap,
        _structured_confirmation_bonus, _sync_gate_with_bet_action, _tier_cap_value,
        _v2_candidate_score_prob, _valid_external_source_count, _weak_home_win_context,
        apply_deep_favorite_loose_euro_guard, apply_pre_match_factor_v2_gate,
        apply_two_one_home_hard_no_bet_gate, apply_weak_home_tail_risk_protection,
        assign_selection_layer, detect_non_minnow_upset_corridor, extract_structured_prematch_factors,
        protocol_downgrade_recommendation_only, finalize_gate_trace, record_gate,
    )
    from legacy_adapter import (
        _abstain_prediction, _adapt_legacy_prediction, _analysis_from_phase1,
        _apply_lopsided_consolation_goal_gate, _apply_score_selector_v2, _compute_model_consensus,
        _direction_pct_display, _goal_range_from_score, _legacy_model_analysis, _legacy_model_score,
        _merge_abstain_analysis, _score_shape_selector,
    )
    from prediction_utils import (
        ALL_SCORE_OTHERS, BETTABLE_ACTIONS, BIG_GOAL_SLOPE_THRESHOLD, BIG_GOAL_TAIL_A6_MAX,
        BIG_GOAL_TAIL_A7_MAX, CRS_FULL_MAP, EXTERNAL_FACT_CONTEXT_TERMS, EXTERNAL_FACT_FIELDS,
        FULL_SPECTRUM_AUDIT_FIELDS, HFTF_MAP, LEAGUE_STYLE_RESEARCH_HINTS, PROMPT_STRIP_KEYS,
        SCORE_OTHERS_AWAY, SCORE_OTHERS_DRAW, SCORE_OTHERS_HOME, STANDARD_TOTAL_GOAL_ODDS, VALID_DIRS,
        _SCORE_RE, _as_dict, _as_list, _clip, _dir_from_any, _direction_cn, _ensure_dir, _exists, _f,
        _hash_obj, _i, _json_compact, _mask_key, _min_tier_ok, _normalize_direction_probs,
        _normalize_score_text, _normalize_top3, _now_ts, _parse_score, _prob_to_float, _safe_json_line,
        _score_btts, _score_direction, _score_display_label, _score_from_candidate, _score_goal_band,
        _score_total, _short_hash, _strip_output_fields, _tier_rank,
    )


AI_NAMES = ["gpt"]
PHASE1_NAMES = ["gpt"]

try:
    from .config import DEFAULT_MODELS, get_model_for
except ImportError:
    from config import DEFAULT_MODELS, get_model_for


if __package__:
    from .display_policy import apply_display_policy as _apply_display_policy
else:
    from display_policy import apply_display_policy as _apply_display_policy


def _env_bool(name: str, default: bool = False) -> bool:
    v = str(os.environ.get(name, str(default))).strip().lower()
    return v in ("1", "true", "yes", "y", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(str(os.environ.get(name, default)).strip()))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.environ.get(name, default)).strip())
    except Exception:
        return default


AI_MOCK_MODE = _env_bool("AI_MOCK_MODE", False)
# Legacy flag removed - each model now uses dedicated URL/KEY
# AI_FORCE_COMMON_GATEWAY = _env_bool("FORCE_COMMON_GATEWAY_URL", True)

AI_RESEARCH_MODE = str(os.environ.get("AI_RESEARCH_MODE", "research")).strip().lower()
if AI_RESEARCH_MODE not in {"production", "enhanced", "research"}:
    AI_RESEARCH_MODE = "research"
AI_RUN_MODE = require_panel_mode(os.environ.get("AI_RUN_MODE", "panel"))
_default_native_web = _default_cross_exam = _default_consistency = False
_default_chunk_size = 6

AI_NATIVE_WEB = _env_bool("AI_NATIVE_WEB", _default_native_web)
AI_REQUIRE_WEB_SOURCES = _env_bool("AI_REQUIRE_WEB_SOURCES", AI_NATIVE_WEB)
AI_WARN_MISSING_PUBLISHED_AT = _env_bool("AI_WARN_MISSING_PUBLISHED_AT", False)
AI_WEB_MAX_SOURCES_PER_MATCH = max(0, _env_int("AI_WEB_MAX_SOURCES_PER_MATCH", 8))
AI_CHUNK_SIZE = max(1, _env_int("AI_BATCH_SIZE", _env_int("AI_CHUNK_SIZE", _default_chunk_size)))
AI_CHUNK_CONCURRENCY = max(1, _env_int("AI_CHUNK_CONCURRENCY", 2))
AI_MODEL_CONCURRENCY = max(1, _env_int("AI_MODEL_CONCURRENCY", AI_CHUNK_CONCURRENCY))
AI_PHASE1_PARALLEL = _env_bool("AI_PHASE1_PARALLEL", True)
# Keep the default prompt budget below the historical 3-4万 token range while
# still allowing explicit environment overrides for larger research runs.
AI_MAX_PROMPT_CHARS_PER_CHUNK = max(30000, _env_int("AI_MAX_PROMPT_CHARS_PER_CHUNK", 60000))
AI_ENABLE_CROSS_EXAM = _env_bool("AI_ENABLE_CROSS_EXAM", _default_cross_exam)
AI_ENABLE_CONSISTENCY_JUDGE = _env_bool("AI_ENABLE_CONSISTENCY_JUDGE", _default_consistency)
AI_ENABLE_FALLBACK_REFEREE = _env_bool("AI_ENABLE_FALLBACK_REFEREE", True)
# Safety: phase1 models are analysts, not final referees. If Gemini/fallback final
# cannot produce a valid row, abstain instead of promoting phase1/Grok into final score.
AI_ALLOW_PHASE1_FINAL_FALLBACK = _env_bool("AI_ALLOW_PHASE1_FINAL_FALLBACK", False)
AI_CONSISTENCY_JUDGE_MODEL = str(os.environ.get("AI_CONSISTENCY_JUDGE_MODEL", "gpt")).strip().lower()
AI_FINAL_REFEREE_MODEL = "gpt"
AI_FALLBACK_REFEREE_MODEL = str(os.environ.get("AI_FALLBACK_REFEREE_MODEL", "gpt")).strip().lower()

AI_READ_TIMEOUT = _env_int("AI_READ_TIMEOUT", 180)
AI_FINAL_READ_TIMEOUT = _env_int("AI_FINAL_READ_TIMEOUT", _env_int("AI_CLAUDE_READ_TIMEOUT", 7200))
AI_CONNECT_TIMEOUT = _env_int("AI_CONNECT_TIMEOUT", 20)
# Plan B: bounded retry for the FINAL referee (and fallback referee) only.
# Pure transport/transient resilience; does NOT touch request URL/key/payload/stream.
AI_FINAL_RETRY_MAX = max(0, _env_int("AI_FINAL_RETRY_MAX", 2))
# 2026-07-03: 单场看门狗。2026-07-02晚Gemini final挂住无响应,
# 7200s读超时×3重试吊死整个run 1h40m。正常单场链5-7分钟,
# 超过40分钟必然异常 → 掐掉该场继续, 不拖死全局。0=禁用。
AI_CHUNK_WATCHDOG_SECONDS = max(0, _env_int("AI_CHUNK_WATCHDOG_SECONDS", 2400))
AI_FINAL_RETRY_BASE_DELAY = _env_int("AI_FINAL_RETRY_BASE_DELAY_MS", 1500)
# phase1/critic 单模型瞬时失败重试次数(2026-07-02: grok频繁整轮缺席"未返回可展示分析")
AI_PHASE1_RETRY_MAX = max(0, _env_int("AI_PHASE1_RETRY_MAX", 1))
# Plan B+: when Gemini final referee fails, GPT runs a 16-role family debate to
# adjudicate the final score (acts as the referee, not a phase1 analyst).
AI_ENABLE_FAMILY_DEBATE_REFEREE = _env_bool("AI_ENABLE_FAMILY_DEBATE_REFEREE", True)
AI_FAMILY_DEBATE_MODEL = str(os.environ.get("AI_FAMILY_DEBATE_MODEL", "gpt")).strip().lower() or "gpt"
AI_HTTP_TOTAL_TIMEOUT = _env_int("AI_HTTP_TOTAL_TIMEOUT", 180)
AI_TEMPERATURE_PHASE1 = _env_float("AI_TEMPERATURE_PHASE1", 0.18)
AI_TEMPERATURE_CRITIC = _env_float("AI_TEMPERATURE_CRITIC", 0.10)
AI_TEMPERATURE_FINAL = _env_float("AI_TEMPERATURE_FINAL", 0.08)
AI_USE_RESPONSE_FORMAT = _env_bool("AI_USE_RESPONSE_FORMAT", True)
AI_SAVE_RAW_RESPONSE = _env_bool("AI_SAVE_RAW_RESPONSE", False)
# 2026-07-02: GPT输出被端点token上限截断→parse_failed→fallback裁判(慢122s/场)。
# >0 时在请求体注入 max_tokens; 0=不注入沿用端点默认。
AI_MAX_OUTPUT_TOKENS = max(0, _env_int("AI_MAX_OUTPUT_TOKENS", 16000))
AI_PARSE_DEBUG = _env_bool("AI_PARSE_DEBUG", False)

AI_PHASE_SNAPSHOT_ENABLED = _env_bool("AI_PHASE_SNAPSHOT_ENABLED", True)
AI_PHASE_RESULT_DIR = str(os.environ.get("AI_PHASE_RESULT_DIR", "data/ai_phase_results_v20")).strip() or "data/ai_phase_results_v20"

AI_FILL_TOP4_WITH_NON_RECOMMENDABLE = _env_bool("AI_FILL_TOP4_WITH_NON_RECOMMENDABLE", False)
MIN_AI_RECOMMEND_TIER = str(os.environ.get("MIN_AI_RECOMMEND_TIER", "B")).strip().upper()

AI_CALL_STATUS: Dict[str, Dict[str, Any]] = {n: {} for n in AI_NAMES}
AI_RESULT_FILES: Dict[str, str] = {}
_LAST_AI_RUN_METADATA: Dict[str, Any] = {}

ENGINE_VERSION = "MAX-v37-GPT-RESEARCH"
ENGINE_ARCHITECTURE = (
    "逐场 GPT 盘口与历史 / GPT 近况与风险独立初审 → GPT 终审；最多三次调用，禁止重试；"
    "保留HHAD让球语义、CRS比分簇、总进球及变化证据和相邻比分审计；"
    "外部事实以实际输入来源为准，证据缺口与推荐闸门独立展示；"
    "v37 总球与净胜差分解、初审分歧与风险比较，核实双方攻守路径，先比较总球区间，终审、次选和风险统一排序；联合矩阵只作对照。"
)


def _deep_find_value(obj: Any, aliases: List[str], skip_keys: Optional[set] = None) -> Any:
    skip_keys = set(skip_keys or [])
    aliases_low = {str(a).lower() for a in aliases}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in aliases_low:
                return v
        for k, v in obj.items():
            if str(k).lower() in skip_keys:
                continue
            found = _deep_find_value(v, aliases, skip_keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for it in obj:
            found = _deep_find_value(it, aliases, skip_keys)
            if found is not None:
                return found
    return None


def _is_change_direction_code(change: Any) -> bool:
    if not isinstance(change, dict) or not change:
        return False
    vals = []
    for k in ("win", "same", "draw", "lose", "home", "away"):
        if k in change:
            vals.append(_f(change.get(k), 999))
    if not vals:
        return False
    return all(v in (-1, 0, 1) for v in vals)


def normalize_match(raw_m: Dict[str, Any]) -> Dict[str, Any]:
    m = dict(raw_m or {})
    nested_keys = ["v2_odds_dict", "odds_dict", "odds", "v2", "odds_v2", "packet", "raw_odds", "data", "detail"]
    for nk in nested_keys:
        if isinstance(m.get(nk), dict):
            for k, v in m[nk].items():
                if k not in m:
                    m[k] = v

    home = m.get("home_team") or m.get("home") or m.get("host") or m.get("team_home") or m.get("homeName") or "Home"
    away = m.get("away_team") or m.get("guest") or m.get("away") or m.get("team_away") or m.get("awayName") or "Away"
    m["home_team"] = home
    m["away_team"] = away
    m["home"] = home
    m["guest"] = away

    skip = {"vote", "change", "points", "information", "prediction", "stats", "smart_signals", "recommendation",
            "espn_prematch", "espn_lines", "titan_1x2", "international_lines"}
    # A missing official price must not inherit a bookmaker or historical quote.
    official = m.get('source') in ('wencai', 'sporttery') and m.get('market_type') in ('open', 'incomplete', 'handicap_only')
    if official:
        from scripts.research_data import odds
        for key in ('sp_home', 'sp_draw', 'sp_away'):
            m[key] = None if m['market_type'] == 'handicap_only' else odds(raw_m.get(key))
    if not official and m.get("sp_home") is None:
        v = _deep_find_value(m, ["win", "odds_win", "spf_sp3", "sp3", "胜"], skip)
        if v is not None:
            m["sp_home"] = v
            m["win"] = v
    if not official and m.get("sp_draw") is None:
        v = _deep_find_value(m, ["draw", "same", "odds_draw", "spf_sp1", "sp1", "平"], skip)
        if v is not None:
            m["sp_draw"] = v
            m["same"] = v
    if not official and m.get("sp_away") is None:
        v = _deep_find_value(m, ["lose", "away_win", "odds_lose", "spf_sp0", "sp0", "负"], skip)
        if v is not None:
            m["sp_away"] = v
            m["lose"] = v

    if "give_ball" not in m:
        m["give_ball"] = m.get("handicap") or m.get("rq") or m.get("let_ball") or ""

    if not isinstance(m.get("change"), dict):
        ch = {}
        for src_key, dst_key in [
            ("change_win", "win"), ("cw", "win"),
            ("change_same", "same"), ("cs", "same"), ("change_draw", "same"),
            ("change_lose", "lose"), ("cl", "lose"), ("change_away", "lose"),
        ]:
            if src_key in m:
                ch[dst_key] = m.get(src_key)
        m["change"] = ch

    m["change_is_direction_code"] = _is_change_direction_code(m.get("change"))
    return m


def _extract_match_list(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    if not isinstance(raw, dict):
        return []

    matches = raw.get("matches")
    if isinstance(matches, list):
        return [x for x in matches if isinstance(x, dict)]

    if isinstance(matches, dict):
        scope = str(raw.get("scope", raw.get("target_mode", "today_only"))).lower()
        preferred_keys = []
        if "today" in scope or scope in ("", "today_only"):
            preferred_keys.extend(["today", "today_only"])
        preferred_keys.extend(["today", "list", "data", "items", "matches"])
        for k in preferred_keys:
            if isinstance(matches.get(k), list):
                return [x for x in matches.get(k, []) if isinstance(x, dict)]
        out: List[Dict[str, Any]] = []
        for v in matches.values():
            if isinstance(v, list):
                out.extend([x for x in v if isinstance(x, dict)])
        if out:
            return out

    if isinstance(raw.get("today"), list):
        return [x for x in raw.get("today", []) if isinstance(x, dict)]

    if isinstance(raw.get("top4"), list) and not matches:
        return [x for x in raw.get("top4", []) if isinstance(x, dict)]

    return []


def _recommend_sort_key(p: Dict[str, Any]) -> Tuple[int, int, int, float]:
    pr = p.get("prediction", {})
    rec = pr.get("recommendation", {}) if isinstance(pr.get("recommendation"), dict) else {}
    tier = _tier_rank(rec.get("tier", "D"))
    is_rec = 1 if bool(rec.get("is_recommended", False)) and not pr.get("is_abstain") else 0
    priority = -_i(rec.get("top4_priority", 999), 999)
    conf = _f(rec.get("bet_confidence", pr.get("confidence", 0)), 0)
    return (is_rec, tier, priority, conf)


def select_top4(preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    eligible = []
    for p in preds:
        pr = p.get("prediction", {})
        rec = pr.get("recommendation", {}) if isinstance(pr.get("recommendation"), dict) else {}
        if pr.get("is_abstain"):
            continue
        action = str(rec.get("bet_action", "")).lower()
        action_ok = not action or action in BETTABLE_ACTIONS
        if bool(rec.get("is_recommended", False)) and bool(pr.get("recommend_gate_pass")) and _min_tier_ok(rec.get("tier", "D")) and action_ok:
            eligible.append(p)
    eligible = sorted(eligible, key=_recommend_sort_key, reverse=True)
    if len(eligible) >= 4 or not AI_FILL_TOP4_WITH_NON_RECOMMENDABLE:
        return eligible[:4]
    rest = [p for p in preds if p not in eligible]
    rest = sorted(rest, key=_recommend_sort_key, reverse=True)
    return (eligible + rest)[:4]


def extract_num(ms: Any) -> int:
    wm = {"一": 1000, "二": 2000, "三": 3000, "四": 4000, "五": 5000, "六": 6000, "日": 7000, "天": 7000}
    base = next((v for k, v in wm.items() if k in str(ms)), 0)
    nums = re.findall(r"\d+", str(ms))
    return base + int(nums[0]) if nums else 9999


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    if loop and loop.is_running():
        import concurrent.futures
        def runner():
            nl = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(nl)
                return nl.run_until_complete(coro)
            finally:
                nl.close()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(runner).result()
    return asyncio.run(coro)


# ============================================================
# 主入口
# ============================================================

def run_predictions(raw: Dict[str, Any], use_ai: bool = True):
    global _LAST_AI_RUN_METADATA
    _LAST_AI_RUN_METADATA = {"run_mode": AI_RUN_MODE, "run_status": "no_eligible_evidence",
                             "request_count": 0, "cache_hits": 0}
    raw_ms = _extract_match_list(raw)
    ms = [normalize_match(m) for m in raw_ms]

    print("\n" + "=" * 92)
    print(f"  [{ENGINE_VERSION}] AI-NATIVE WEB-AUGMENTED ANCHOR-AUDIT | {len(ms)} 场 | GPT 终审 / v37 净胜差与反向复核 | chunk={AI_CHUNK_SIZE} | mock={AI_MOCK_MODE}")
    print("=" * 92)

    try:
        from .prematch_guard import prematch_status, enforce_publication_gate
    except ImportError:
        from prematch_guard import prematch_status, enforce_publication_gate
    guarded = AI_RUN_MODE in {"single_pass", "panel"} and not AI_MOCK_MODE
    if guarded:
        try:
            from .fixture_identity import dedupe_predictions
        except ImportError:
            from fixture_identity import dedupe_predictions
        ms = dedupe_predictions(ms)
    statuses = {i: prematch_status(m) for i, m in enumerate(ms, 1)} if guarded else {}
    evidence_all = [build_evidence_packet(m, i) for i, m in enumerate(ms, 1)
                    if not guarded or statuses[i] == "eligible"]

    ai_final: Dict[int, Dict[str, Any]] = {}
    if use_ai and evidence_all:
        try:
            ai_final = _run_async(run_ai_native_web(evidence_all))
        except Exception as e:
            logger.error(f"GPT analysis failed: {type(e).__name__}")
            _LAST_AI_RUN_METADATA.update(run_status="failed", error_type=type(e).__name__)
            ai_final = {}
    elif not use_ai:
        print("  [AI-NATIVE] use_ai=False → 全部弃权，不启用本地足球兜底")

    res = []
    for i, m in enumerate(ms, 1):
        ai_r = ai_final.get(i) or _abstain_ai_prediction(i, statuses.get(i, "missing_final_ai_result"))
        pred = adapt_ai_to_frontend(ai_r, m) if not ai_r.get("final_direction") == "abstain" else _merge_abstain_analysis(_abstain_prediction(ai_r.get("reason", "abstain")), ai_r, ai_r.get("reason", "abstain"))
        pred["ai_call_status"] = copy.deepcopy(ai_r.get("ai_call_status", {}))
        pred["phase1_model_outputs"] = copy.deepcopy(ai_r.get("phase1_model_outputs", {}))
        pred["role_reports"] = copy.deepcopy(ai_r.get("role_reports", {}))
        pred['cache_hit'] = bool(ai_r.get('cache_hit'))
        pred['partial_panel'] = bool(ai_r.get('partial_panel'))
        pred["prediction_completed_at"] = ai_r.get("prediction_completed_at", datetime.now(timezone.utc).isoformat())
        pred["evidence_hash"] = ai_r.get("evidence_hash")
        pred["ai_run_metadata"] = copy.deepcopy(_LAST_AI_RUN_METADATA)
        try:
            from league_context import build_league_context
        except ImportError:
            from .league_context import build_league_context
        pred["league_context"] = build_league_context(m)
        row = {**m, "prediction": pred}
        if guarded:
            enforce_publication_gate(row, datetime.now(timezone.utc))
        finalize_gate_trace(pred)
        res.append(row)
        if pred.get("is_abstain"):
            print(f"  [{i}] {m.get('home_team')} vs {m.get('away_team')} => 弃权")
        else:
            rec = pred.get("recommendation", {})
            gate = "PASS" if pred.get("recommend_gate_pass") else "NO-GATE"
            print(
                f"  [{i}] {m.get('home_team')} vs {m.get('away_team')} => "
                f"{pred['result']} ({pred['predicted_score']}) | tier:{rec.get('tier')} | "
                f"AI_CF:{rec.get('bet_confidence')} | gate:{gate} | source:{pred.get('decision_source')}"
            )

    if SCORE_SELECTOR_V2_ENABLED and AI_RUN_MODE == 'panel':
        if __package__:
            from .score_selector_v2 import validate_score_distribution
        else:
            from score_selector_v2 import validate_score_distribution
        validate_score_distribution(res)
    for item in res:
        _apply_display_policy(item['prediction'])
    t4 = select_top4(res)
    t4_ids = set(id(x) for x in t4)
    for r in res:
        r["is_top4_candidate"] = id(r) in t4_ids
        r["is_recommended"] = bool(id(r) in t4_ids and r.get("prediction", {}).get("recommend_gate_pass"))
        r["is_strict_recommended"] = r["is_recommended"]

    res.sort(key=lambda x: extract_num(x.get("match_num", "")))
    return res, t4


def adapt_ai_to_frontend(ai_r: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    if str(ai_r.get('analysis_policy', '')).startswith('score-first-') and ai_r.get('final_direction') != 'abstain':
        try:
            from .score_policy import adapt_prediction
            from .linked_markets import candidate_market_paths
        except ImportError:
            from score_policy import adapt_prediction
            from linked_markets import candidate_market_paths
        pred = adapt_prediction(sys.modules[__name__], ai_r, match_obj)
        quotes = pred["market_quotes"]
        inputs = dict(match_obj)
        movement = inputs.get("odds_movement")
        inputs["odds_movement"] = {
            key: [_f(v) for v in history]
            for key, history in (movement.items() if isinstance(movement, dict) else ())
            if key in {"home", "draw", "away"} and isinstance(history, list)
            and all(_f(v) > 1 for v in history)
        }
        for key in ("sp_home", "sp_draw", "sp_away", "strength_diff", "a4", "a5", "a6", "a7"):
            if key in inputs:
                inputs[key] = _f(inputs[key])
        inputs.update({"sp_" + label: price for label, price in quotes["result"].items()})
        inputs.update({"sp_" + score.replace("-", "_"): price
                       for score, price in quotes["correct_score"].items()})
        score = pred["predicted_score"]
        audit = pred.get("score_refine_audit", {})
        candidates = pred.get("top3", [])
        first = next((c for c in candidates if c.get("score") == score), None)
        if audit.get("changed"):
            first = {"score": score, "prob": None, "logic": "联合矩阵主比分 · " + pred["score_scenarios"]["selection"]}
            pred["decision_source"] = "gpt_panel:v31_joint_matrix"
            pred["goal_band"] = _score_goal_band(score)
        pred["top3"] = ([first or {"score": score, "prob": None, "logic": "GPT 终审"}] +
                        [c for c in candidates if c.get("score") != score])[:3]
        original_ranking = list(pred["top3"])
        from scripts.secondary_score import register_comparison
        current = ai_r.get('analysis_policy') in ('score-first-v33', 'score-first-v34', 'score-first-v36', 'score-first-v37')
        register_comparison(pred, quotes, match_obj.get('forward_score_review') or {}, audit_only=current)
        from scripts.score_balance import apply_balance
        apply_balance(pred, quotes, match_obj, audit_only=current)
        from scripts.adaptive_lines import apply_lines
        apply_lines(pred, audit_only=current)
        from scripts.score_transition import apply_transitions
        latest = pred.get('analysis_policy') == 'score-first-v37'
        if latest:
            from scripts.score_paths import fix_slots, summarize_paths
            fix_slots(pred, original_ranking, pred.get('risk_score_candidates') or [])
        apply_transitions(pred, original_ranking, full_review=current)
        if latest:
            pred['path_review'] = summarize_paths(pred)
        if pred["predicted_score"] != score:
            pred["goal_band"] = _score_goal_band(pred["predicted_score"])
        pred["candidate_market_paths"] = candidate_market_paths(pred, quotes, pred["linked_markets"]["home_handicap"])
        pred["top_score_candidates"] = [(c["score"], None) for c in pred["top3"]]
        pred["recommendation_grade"] = pred["recommendation_tier"]
        return _enrich_v27(pred, inputs)
    ai_r = {**ai_r, 'gate_log': []}
    apply_weak_home_tail_risk_protection(ai_r)
    pred = _adapt_legacy_prediction(ai_r, match_obj)
    if isinstance(pred, dict):
        pred['gate_log'] = ai_r['gate_log']
    if not isinstance(pred, dict):
        return pred
    if pred.get("is_abstain"):
        reason = str((ai_r.get("validation_warnings") or pred.get("recommend_gate_reasons") or ["AI全部失败或最终弃权"])[0]) if isinstance(ai_r, dict) else "AI全部失败或最终弃权"
        return _merge_abstain_analysis(pred, ai_r if isinstance(ai_r, dict) else {}, reason)
    raw_item = ai_r.get("raw_item", {}) if isinstance(ai_r.get("raw_item"), dict) else {}
    for k in [
        "league_motivation_audit", "market_probs",
        "score_cluster_audit", "sharp_money_audit", "recommendation_components", "risk_score_candidates",
        "tail_risk_flags", "confidence_downgrade_reason", "market_audit",
        "goal_market_audit", "market_conflicts", "candidate_scores", "public_heat_audit",
        "packet_news_risk_audit", "trap_candidates", "final_score_audit", "family_debate",
        *EXTERNAL_FACT_FIELDS, *FULL_SPECTRUM_AUDIT_FIELDS,
    ]:
        v = ai_r.get(k, None)
        if v in (None, {}, []):
            v = raw_item.get(k, None)
        if k == "evidence_quality_score" and v not in (None, ""):
            pred[k] = int(_clip(_f(v, 0), 0, 100))
        elif v not in (None, {}, []):
            pred[k] = v
    # 本地只做推荐风控展示/降级，不改方向和比分。
    try:
        # 兼容旧版本回归测试中，如果传入 apply_weak_home_tail_risk_protection 处理过的 row
        # 它的 row["recommendation"] 已经修改过，但 _adapt_legacy_prediction 底层（即 adapt_ai_to_frontend）
        # 它是基于最原始的 raw_item 重新取 rec = ai_r.get("recommendation")。
        # 因此，我们需要确保这里的 pred (即 _adapt_legacy_prediction 返回的 dict)
        # 中的 recommendation、confidence、display_confidence 等指标能完美体现被 weak_home_tail 降级之后的值！
        if ai_r.get("recommendation", {}).get("original_bet_confidence") is not None:
            pred["recommendation"] = ai_r.get("recommendation")
            pred["confidence"] = int(_clip(_f(ai_r.get("recommendation", {}).get("original_bet_confidence", pred.get("confidence", 0)), 0), 0, 100))
            pred["display_confidence"] = ai_r.get("recommendation", {}).get("display_bet_confidence", pred.get("display_confidence", pred["confidence"]))
            pred["risk_adjusted_confidence"] = ai_r.get("recommendation", {}).get("risk_adjusted_bet_confidence", pred.get("risk_adjusted_confidence", pred["confidence"]))

        protocol_downgrade_recommendation_only(pred)
        rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
        tier = str(rec.get("tier", "D")).upper()
        pred["recommendation_tier"] = tier
        pred["recommend_gate_pass"] = bool(rec.get("is_recommended", False)) and _min_tier_ok(tier)
        pred["recommend_gate_reasons"] = [] if pred["recommend_gate_pass"] else ["ai_not_recommended_or_below_min_tier_or_v203_component_downgrade"]
        pred["direction_tier"] = tier
        pred["score_tier"] = tier
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"v203_recommendation_component_downgrade_error:{str(e)[:120]}")
    # v20.7 P0 去污: 泊松影子矩阵已删除,不再注入 matrix_*(泊松出身)字段。
    # 读盘比分/方向完全由 AI 读盘得出,严禁机械数理锚反向污染盘感。
    try:
        apply_two_one_home_hard_no_bet_gate(pred)
        rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
        tier = str(rec.get("tier", "D")).upper()
        pred["recommendation_tier"] = tier
        pred["recommend_gate_pass"] = bool(rec.get("is_recommended", False)) and _min_tier_ok(tier)
        if not pred["recommend_gate_pass"]:
            pred.setdefault("recommend_gate_reasons", []).append("ai_not_recommended_or_two_one_tail_gate")
            pred["recommend_gate_reasons"] = list(dict.fromkeys(pred.get("recommend_gate_reasons", [])))
        pred["direction_tier"] = tier
        pred["score_tier"] = tier
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"two_one_hard_gate_error:{str(e)[:120]}")
    try:
        apply_deep_favorite_loose_euro_guard(pred, match_obj)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"deep_favorite_loose_euro_guard_error:{str(e)[:120]}")
    try:
        apply_pre_match_factor_v2_gate(pred, match_obj)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"prematch_v2_gate_error:{str(e)[:120]}")
    try:
        _apply_external_fact_source_gate(pred)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"external_fact_source_gate_error:{str(e)[:120]}")
    try:
        _apply_direction_candidate_consistency_gate(pred)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"direction_candidate_consistency_gate_error:{str(e)[:120]}")
    try:
        _apply_contrarian_market_claim_gate(pred)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"contrarian_market_claim_gate_error:{str(e)[:120]}")
    try:
        if AI_RUN_MODE not in {"single_pass", "panel"}:
            _score_shape_selector(pred, match_obj)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"score_shape_selector_error:{str(e)[:120]}")
    # [补丁A1 2026-06-22] 禁用 consolation gate: 第一轮27场回测净收益=0,
    # 且方向与赛果相反(大胜场x-1比x-0更高频),一旦触发只会打碎唯一可能命中的x-1大胜。
    # 保留函数代码以可追溯,仅摘除调用(回测确认禁用为零回归纯收益)。
    # try:
    #     _apply_lopsided_consolation_goal_gate(pred)
    # except Exception as e:
    #     pred.setdefault("validation_warnings", []).append(f"lopsided_consolation_goal_gate_error:{str(e)[:120]}")
    try:
        _apply_low_confidence_draw_guard(pred)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"low_confidence_draw_guard_error:{str(e)[:120]}")
    try:
        assign_selection_layer(pred, match_obj)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"selection_layer_error:{str(e)[:120]}")
    try:
        _sync_gate_with_bet_action(pred)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"gate_action_sync_error:{str(e)[:120]}")
    # 下注推荐：本地确定性，基于全部 gate 终态赔率算期望值，只新增字段。
    try:
        _apply_bet_recommendation_gate(pred, match_obj)
    except Exception as e:
        pred.setdefault("validation_warnings", []).append(f"bet_recommendation_gate_error:{str(e)[:120]}")

    return _enrich_v27(pred, match_obj)


def _enrich_v27(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    # ============================================================================
    # v27新增：集成新模块
    # ============================================================================

    # 1. 标注静态球队档案和有来源的同主客场比分样本。
    if TEAM_DNA_ENABLED and not pred.get("is_abstain"):
        try:
            forms = pred.get("recent_form") or {}
            pred["team_dna_analysis"] = {
                side + "_dna": live_dna(match_obj.get(side + "_team", ""), side, forms.get(side),
                                       pred.get("predicted_score"))
                for side in ("home", "away")
            }
            pred["team_dna_analysis"]["dna_confidence"] = None
        except Exception as e:
            pred.setdefault("validation_warnings", []).append(f"team_dna_error:{str(e)[:120]}")

    # 2. 庄家赔率逆向分析（风险评估）
    if BOOKMAKER_REVERSE_ENABLED and not pred.get("is_abstain"):
        try:
            # 执行赔率逆向工程
            bookmaker_analysis = reverse_engineer_odds(match_obj)

            # 应用庄家调整（可能降低信心度或推荐等级）
            pred = apply_bookmaker_adjustment(pred, bookmaker_analysis)
            if pred.get("analysis_policy") in {"score-first-v29", "score-first-v30", "score-first-v31", "score-first-v33", "score-first-v34", "score-first-v36", "score-first-v37"}:
                grade = pred["recommendation_grade"]
                previous_tier = pred.get('recommendation_tier')
                rec = pred["recommendation"]
                rec.update(tier=grade, bet_confidence=pred["confidence"])
                pred["recommendation_tier"] = grade
                if not _min_tier_ok(grade):
                    rec["is_recommended"] = False
                    pred["recommend_gate_pass"] = False
                if previous_tier != grade:
                    record_gate(pred, 'bookmaker_reverse', 'high_market_risk', grade)

            # 记录庄家分析
            pred.setdefault("validation_warnings", []).append(
                f"bookmaker_reverse:risk={bookmaker_analysis['risk_level']}|"
                f"traps={len(bookmaker_analysis['trap_signals'])}|"
                f"intent={bookmaker_analysis['bookmaker_intent'].get('primary_direction', 'unknown')}"
            )

        except Exception as e:
            pred.setdefault("validation_warnings", []).append(f"bookmaker_reverse_error:{str(e)[:120]}")

    # 3. 顶级前端数据生成（UI增强）
    if ELITE_FRONTEND_ENABLED and not pred.get("is_abstain"):
        try:
            # 生成完整的前端展示数据
            pred = enhance_prediction_with_elite_frontend(pred, match_obj)

            pred.setdefault("validation_warnings", []).append("elite_frontend:enhanced")

        except Exception as e:
            pred.setdefault("validation_warnings", []).append(f"elite_frontend_error:{str(e)[:120]}")

    # ============================================================================
    # 结束v27新增模块
    # ============================================================================

    pred["engine_version"] = ENGINE_VERSION
    pred["engine_architecture"] = ENGINE_ARCHITECTURE
    return _apply_display_policy(finalize_gate_trace(pred))


if __name__ == "__main__":
    logger.info(f"{ENGINE_VERSION} 启动")
    print(f"✅ {ENGINE_VERSION} 加载完成")
    print(f"   架构: {ENGINE_ARCHITECTURE}")
    print("   模式: 完整版；保留AI模块调用链；新增Sharp/CRS簇/HHAD/相邻比分审计；本地不改最终足球判断。")
