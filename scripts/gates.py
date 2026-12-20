"""Recommendation-only checks, tier caps and prematch risk evidence."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .evidence_builder import (
        _parse_handicap_value,
    )
    from .prediction_utils import (
        BETTABLE_ACTIONS, CRS_FULL_MAP, EXTERNAL_FACT_CONTEXT_TERMS, HFTF_MAP, VALID_DIRS, _as_dict,
        _clip, _f, _i, _json_compact, _min_tier_ok, _normalize_direction_probs, _parse_score,
        _prob_to_float, _score_direction, _score_from_candidate, _score_total, prediction_engine,
    )
else:
    from evidence_builder import (
        _parse_handicap_value,
    )
    from prediction_utils import (
        BETTABLE_ACTIONS, CRS_FULL_MAP, EXTERNAL_FACT_CONTEXT_TERMS, HFTF_MAP, VALID_DIRS, _as_dict,
        _clip, _f, _i, _json_compact, _min_tier_ok, _normalize_direction_probs, _parse_score,
        _prob_to_float, _score_direction, _score_from_candidate, _score_total, prediction_engine,
    )


NON_MINNOW_AWAY_ODDS_MAX = 4.5


UPSET_CORRIDOR_HOME_PROB_MAX = 0.55


_UPSET_SCORE_KEYS = [("1-2", "l12"), ("0-1", "l01"), ("0-2", "l02"),
                     ("1-3", "l13"), ("2-3", "l23"), ("0-3", "l03"),
                     ("2-2", "d22"), ("1-1", "d11")]


_UPSET_ODDS_SIGNAL_MAX = 10.0


def detect_non_minnow_upset_corridor(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """检测非鱼腩冷门走廊: 客队不是鱼腩(赔率<4.5) + 主胜概率被市场高估.
    巴西vs挪威型: 挪威客胜赔3.0-4.5范围, 非鱼腩, 但市场过度定价巴西.
    输出: upset_corridor / upset_evidence / upset_scores
    """
    out = {"upset_corridor": False, "upset_evidence": [], "upset_scores": []}
    away_odds = _f(match_obj.get("away_win_odds", match_obj.get("l_odds", 0)), 0)
    home_odds = _f(match_obj.get("home_win_odds", match_obj.get("w_odds", 0)), 0)
    if away_odds <= 0 or home_odds <= 0:
        return out
    if away_odds > NON_MINNOW_AWAY_ODDS_MAX or away_odds < 1.8:
        return out
    total_implied = 1.0 / home_odds + 1.0 / away_odds + 1.0 / _f(match_obj.get("draw_odds", match_obj.get("d_odds", 0)), 3.5)
    home_prob = (1.0 / home_odds) / total_implied if total_implied > 0 else 0
    if home_prob >= UPSET_CORRIDOR_HOME_PROB_MAX:
        return out
    upset_scores = []
    for sc, key in _UPSET_SCORE_KEYS:
        odd = _f(match_obj.get(key), 0.0)
        if 1.01 < odd <= _UPSET_ODDS_SIGNAL_MAX:
            upset_scores.append((odd, sc))
    upset_scores.sort()
    scores = [sc for _, sc in upset_scores[:4]]
    evidence = [
        f"away_odds={away_odds:.2f} (非鱼腩, <{NON_MINNOW_AWAY_ODDS_MAX})",
        f"home_prob={home_prob:.1%} (<{UPSET_CORRIDOR_HOME_PROB_MAX:.0%} 未压倒)",
        f"away_upset_scores={scores}",
    ]
    out.update({
        "upset_corridor": len(upset_scores) >= 2,
        "upset_evidence": evidence,
        "upset_scores": scores,
    })
    return out


def _valid_external_source_count(web_research: Dict[str, Any], external_fact_table: Any = None) -> int:
    count = 0
    sources = web_research.get("sources", []) if isinstance(web_research, dict) else []
    if isinstance(sources, list):
        for src in sources:
            if not isinstance(src, dict):
                continue
            url = str(src.get("url", "")).strip()
            title = str(src.get("title", src.get("source_title", ""))).strip()
            claim = str(src.get("claim", "")).strip()
            if url and url != "#" and (title or claim):
                count += 1
    if isinstance(external_fact_table, list):
        for fact in external_fact_table:
            if not isinstance(fact, dict):
                continue
            url = str(fact.get("source_url", fact.get("url", ""))).strip()
            claim = str(fact.get("claim", "")).strip()
            if url and url != "#" and claim:
                count += 1
    return count


def _external_context_text(pred: Dict[str, Any]) -> str:
    return _json_compact({
        "reading_summary": pred.get("reading_summary"),
        "reason": pred.get("reason"),
        "ai_native_reason": pred.get("ai_native_reason"),
        "ai_score_reason": pred.get("ai_score_reason"),
        "final_ai_analysis": pred.get("final_ai_analysis"),
        "final_referee_analysis": pred.get("final_referee_analysis"),
        "contextual_logic": pred.get("contextual_logic"),
        "recommendation": pred.get("recommendation"),
        "external_fact_table": pred.get("external_fact_table"),
        "external_facts_decision_impact": pred.get("external_facts_decision_impact"),
    }, 5000).lower()


def finalize_gate_trace(pred: dict) -> dict:
    """Snapshot actual decisions. Advisory hints are deliberately not vetoes."""
    rec = _as_dict(pred.get('recommendation'))
    tier = str(rec.get('tier') or pred.get('recommendation_tier') or 'D').upper()
    log = pred.setdefault('gate_log', [])
    passed = bool(pred.get('recommend_gate_pass', rec.get('is_recommended', False)))
    if pred.get('is_abstain') or rec.get('is_recommended') is False:
        passed = False
    action = str(rec.get('bet_action') or pred.get('bet_action') or '').lower()
    if action and action not in BETTABLE_ACTIONS:
        passed = False
    if not passed and rec:
        rec['is_recommended'] = False
        if not action or action in BETTABLE_ACTIONS:
            action = 'no_bet' if tier == 'D' or pred.get('is_abstain') else 'observe'
        rec['bet_action'] = action
    if action:
        pred['bet_action'] = action
    pred['recommend_gate_pass'] = passed
    pred['recommendation_tier'] = tier
    pred['gate_trace'] = {'triggered': list(dict.fromkeys(item['gate'] for item in log)),
                          'final_tier': tier, 'recommend_gate_pass': passed}
    return pred


def record_gate(pred: dict, gate: str, reason: str, max_tier=None) -> None:
    """Record a real cap or a recommendation hold, never a score decision."""
    log = pred.setdefault('gate_log', [])
    entry = {'gate': gate, 'reason': reason, 'max_tier': max_tier}
    if entry not in log:
        log.append(entry)
    finalize_gate_trace(pred)


def _cap_to_c_observe(pred: Dict[str, Any], warnings: List[str], reason: str, tag_list: List[str], downgrade_msg: str) -> None:
    """P1 硬闸统一降级动作: tier 封顶 C + 不推荐 + observe + gate 不过。"""
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec
    current_tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    rec["tier"] = "C" if _tier_cap_value(current_tier) > _tier_cap_value("C") else current_tier
    rec["is_recommended"] = False
    rec["bet_action"] = "observe"
    tags = rec.get("risk_tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    tags.extend(tag_list)
    rec["risk_tags"] = list(dict.fromkeys(str(t) for t in tags if str(t).strip()))[:24]
    pred["recommendation_tier"] = rec["tier"]
    pred["recommend_gate_pass"] = False
    pred.setdefault("recommend_gate_reasons", []).append(reason)
    if not pred.get("confidence_downgrade_reason"):
        pred["confidence_downgrade_reason"] = downgrade_msg
    warnings.extend(tag_list)
    record_gate(pred, reason, downgrade_msg, "C")


def _apply_external_fact_source_gate(pred: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    web = pred.get("web_research", {}) if isinstance(pred.get("web_research"), dict) else {}
    valid_sources = _valid_external_source_count(web, pred.get("external_fact_table"))
    warnings = pred.setdefault("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = [str(warnings)] if warnings else []
        pred["validation_warnings"] = warnings
    sources = web.get("sources", []) if isinstance(web.get("sources", []), list) else []
    if sources and valid_sources < len(sources):
        warnings.append("external_source_url_missing_or_invalid")

    text = _external_context_text(pred)
    needs_external_source = any(term.lower() in text for term in EXTERNAL_FACT_CONTEXT_TERMS)
    evidence_quality = _normalize_external_evidence_quality(pred)

    if valid_sources == 0 and needs_external_source:
        _cap_to_c_observe(
            pred, warnings,
            "external_fact_without_source",
            ["external_fact_without_source", "missing_external_confirmation"],
            "missing_external_confirmation: 外部事实论据缺少有效来源，禁止升权。",
        )

    # P1 硬闸 3: evidence_quality 低于 50 从单纯 warning 升级为硬降级。
    if 0 < evidence_quality < 50:
        warnings.append("external_evidence_quality_below_50")
        if needs_external_source:
            _cap_to_c_observe(
                pred, warnings,
                "external_evidence_quality_below_50",
                ["external_evidence_quality_below_50"],
                "external_evidence_quality_below_50: 证据质量<50，禁止依赖外部事实升权。",
            )

    # P1 硬闸 2: source_conflict_audit 未解决冲突 -> 硬降级。
    if _has_unresolved_source_conflict(pred) and needs_external_source:
        _cap_to_c_observe(
            pred, warnings,
            "unresolved_source_conflict",
            ["unresolved_source_conflict"],
            "unresolved_source_conflict: 来源冲突未解决，禁止升权。",
        )

    # P1 硬闸 1: external_fact 全部 stale/过旧 -> 硬降级。
    if _all_external_facts_stale(pred) and needs_external_source:
        _cap_to_c_observe(
            pred, warnings,
            "external_facts_all_stale",
            ["external_facts_all_stale"],
            "external_facts_all_stale: 外部事实均过时，禁止依赖陈旧情报升权。",
        )

    pred["validation_warnings"] = list(dict.fromkeys(warnings))
    return pred


def _has_unresolved_source_conflict(pred: Dict[str, Any]) -> bool:
    """P1: source_conflict_audit.has_conflict=true 且 conflicts 非空 => 未解决冲突。"""
    audit = pred.get("source_conflict_audit")
    if not isinstance(audit, dict):
        return False
    if not audit.get("has_conflict"):
        return False
    conflicts = audit.get("conflicts")
    return isinstance(conflicts, list) and len(conflicts) > 0


_FRESH_TOKENS = ("same_day", "recent_3d", "recent", "live", "fresh", "today")


_STALE_TOKENS = ("stale", "expired", "old", "outdated")


def _all_external_facts_stale(pred: Dict[str, Any]) -> bool:
    """P1: external_fact_table 非空且所有条目 freshness 都是 stale/过旧 => 返回 True。
    谨慎便: 只要有任一条 fresh 或 freshness 未知(unknown/空)就不判 stale，避免误杀。"""
    facts = pred.get("external_fact_table")
    if not isinstance(facts, list) or not facts:
        return False
    saw_any = False
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        fr = str(fact.get("freshness", "")).strip().lower()
        if not fr or fr == "unknown":
            return False  # 未知新鲜度不当 stale，不误杀
        if any(tok in fr for tok in _FRESH_TOKENS):
            return False  # 有新鲜来源 -> 不是全 stale
        if any(tok in fr for tok in _STALE_TOKENS):
            saw_any = True
            continue
        return False  # 不识别的 freshness 值保守不判 stale
    return saw_any


def _source_quality_floor_and_cap(web_research: Dict[str, Any], external_fact_table: Any = None) -> Tuple[int, List[str]]:
    warnings: List[str] = []
    sources = web_research.get("sources", []) if isinstance(web_research, dict) else []
    total_sources = len(sources) if isinstance(sources, list) else 0
    valid_sources = _valid_external_source_count(web_research, external_fact_table)
    if valid_sources <= 0:
        if total_sources:
            warnings.append("external_source_url_missing_or_invalid")
            return 40, warnings
        warnings.append("missing_external_confirmation")
        return 30, warnings
    if valid_sources == 1:
        return 75, warnings
    return 100, warnings


def _normalize_external_evidence_quality(pred: Dict[str, Any]) -> int:
    web = pred.get("web_research", {}) if isinstance(pred.get("web_research"), dict) else {}
    raw_score = int(_clip(_f(pred.get("evidence_quality_score", 0), 0), 0, 100))
    cap, warnings = _source_quality_floor_and_cap(web, pred.get("external_fact_table"))
    normalized = min(raw_score, cap) if raw_score else 0
    existing = pred.setdefault("validation_warnings", [])
    if not isinstance(existing, list):
        existing = [str(existing)] if existing else []
    existing.extend(warnings)
    pred["validation_warnings"] = list(dict.fromkeys(existing))
    pred["evidence_quality_score"] = normalized
    return normalized


def _direction_probability_for(pred: Dict[str, Any], direction: str) -> float:
    probs = pred.get("direction_probs", {}) if isinstance(pred.get("direction_probs"), dict) else {}
    value = _f(probs.get(direction), 0.0)
    if value:
        return value
    pct_keys = {"home": "home_win_pct", "draw": "draw_pct", "away": "away_win_pct"}
    return _f(pred.get(pct_keys.get(direction, "")), 0.0)


def _max_direction_probability(pred: Dict[str, Any]) -> Tuple[str, float]:
    probs = pred.get("direction_probs", {}) if isinstance(pred.get("direction_probs"), dict) else {}
    rows = [(d, _direction_probability_for({**pred, "direction_probs": probs}, d)) for d in VALID_DIRS]
    return max(rows, key=lambda x: x[1]) if rows else ("", 0.0)


def _v2_candidate_score_prob(candidate: Any) -> Tuple[str, float]:
    if isinstance(candidate, dict):
        return _score_from_candidate(candidate.get("score")), _f(candidate.get("prob"), 0.0)
    if isinstance(candidate, (list, tuple)) and candidate:
        return _score_from_candidate(candidate[0]), _f(candidate[1] if len(candidate) > 1 else 0.0, 0.0)
    return _score_from_candidate(candidate), 0.0


def _cap_to_observe(pred: Dict[str, Any], reason: str, max_tier: str = "C") -> None:
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec
    current_tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    rec["tier"] = max_tier if _tier_cap_value(current_tier) > _tier_cap_value(max_tier) else current_tier
    rec["is_recommended"] = False
    rec["bet_action"] = "observe"
    pred["recommendation_tier"] = rec["tier"]
    pred["recommend_gate_pass"] = False
    reasons = pred.setdefault("recommend_gate_reasons", [])
    if not isinstance(reasons, list):
        reasons = [str(reasons)] if reasons else []
        pred["recommend_gate_reasons"] = reasons
    reasons.append(reason)
    warnings = pred.setdefault("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = [str(warnings)] if warnings else []
        pred["validation_warnings"] = warnings
    warnings.append(reason)
    pred["recommend_gate_reasons"] = list(dict.fromkeys(reasons))
    pred["validation_warnings"] = list(dict.fromkeys(warnings))
    record_gate(pred, reason.split(":", 1)[0], reason, max_tier)


def _apply_direction_candidate_consistency_gate(pred: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    final_dir = str(pred.get("final_direction", ""))
    if final_dir in VALID_DIRS:
        max_dir, max_prob = _max_direction_probability(pred)
        final_prob = _direction_probability_for(pred, final_dir)
        if max_dir in VALID_DIRS and max_dir != final_dir and max_prob - final_prob >= 3.0:
            _cap_to_observe(pred, "direction_probability_not_supporting_final_direction", "C")
    top3 = pred.get("top3", []) if isinstance(pred.get("top3"), list) else []
    if not top3:
        top3 = pred.get("top_score_candidates", []) if isinstance(pred.get("top_score_candidates"), list) else []
    if len(top3) >= 2:
        first_score, first_prob = _v2_candidate_score_prob(top3[0])
        predicted_score = _score_from_candidate(pred.get("predicted_score"))
        higher_later = any(_v2_candidate_score_prob(x)[1] > first_prob + 0.01 for x in top3[1:])
        if first_score == predicted_score and higher_later:
            _cap_to_observe(pred, "top3_probability_order_conflict", "C")
    return pred


CONTRARIAN_MARKET_TERMS = ["反向steam", "steam", "造热", "大热必死", "诱盘", "反打", "聪明钱", "sharp", "rlm", "reverse line"]


MARKET_SOURCE_TERMS = ["market", "odds", "盘口", "赔率", "亚盘", "大小球", "market_snapshot", "pinnacle", "bet365", "william"]


def _has_valid_market_source(pred: Dict[str, Any]) -> bool:
    web = pred.get("web_research", {}) if isinstance(pred.get("web_research"), dict) else {}
    sources = web.get("sources", []) if isinstance(web.get("sources", []), list) else []
    facts = pred.get("external_fact_table", []) if isinstance(pred.get("external_fact_table", []), list) else []
    for row in sources + facts:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url", row.get("source_url", ""))).strip()
        if not url or url == "#":
            continue
        text = _json_compact(row, 1200).lower()
        if any(term.lower() in text for term in MARKET_SOURCE_TERMS):
            return True
    return False


def _apply_contrarian_market_claim_gate(pred: Dict[str, Any]) -> Dict[str, Any]:
    text = _external_context_text(pred)
    if any(term.lower() in text for term in CONTRARIAN_MARKET_TERMS) and not _has_valid_market_source(pred):
        _cap_to_observe(pred, "contrarian_market_claim_without_valid_market_source", "C")
    return pred


BET_RECO_BUDGET = 200          # 每场总预算(元)


BET_RECO_MIN_STAKE = 20        # 单注下限(元)


BET_RECO_STAKE_STEP = 5        # 金额取整步长(元)


BET_RECO_NO_BET_ACTIONS = {"no_bet", "observe"}


BET_RECO_DISCLAIMER = "算法推荐，非盈利保证；金额仅为基于期望值的分配建议，是否下注请自行决定。"


def _bet_score_zh(score: str) -> str:
    """正确比分中文标签，区分 0-0/1-1/2-2 平局三态。"""
    return str(score)


def _extract_market_odds(match_obj: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """把 match_obj 原始赔率规整为 {market: {selection: odds}}。无赔率的玩法不生成键。"""
    if not isinstance(match_obj, dict):
        match_obj = {}
    out: Dict[str, Dict[str, float]] = {}

    # 正确比分
    cs: Dict[str, float] = {}
    for sc, key in CRS_FULL_MAP.items():
        o = _f(match_obj.get(key), 0.0)
        if o > 1.01:
            cs[sc] = o
    if cs:
        out["correct_score"] = cs

    # 胜平负 1X2
    onex2: Dict[str, float] = {}
    h = _f(match_obj.get("sp_home", match_obj.get("win")), 0.0)
    d = _f(match_obj.get("sp_draw", match_obj.get("same")), 0.0)
    a = _f(match_obj.get("sp_away", match_obj.get("lose")), 0.0)
    if h > 1.01:
        onex2["home"] = h
    if d > 1.01:
        onex2["draw"] = d
    if a > 1.01:
        onex2["away"] = a
    if onex2:
        out["one_x_two"] = onex2

    # 总进球数 a0-a7
    tg: Dict[str, float] = {}
    for n in range(8):
        o = _f(match_obj.get(f"a{n}"), 0.0)
        if o > 1.01:
            tg[str(n)] = o
    if tg:
        out["total_goals"] = tg
        # Exact total-goal contracts are not executable over/under quotes.

    # 半全场 HFTF（缺字段跳过）
    hf: Dict[str, float] = {}
    for code, label in HFTF_MAP.items():
        o = _f(match_obj.get(code), 0.0)
        if o > 1.01:
            hf[label] = o
    if hf:
        out["half_full"] = hf

    return out


def _bet_p_model_for_score(pred: Dict[str, Any], score: str) -> float:
    """Read absolute model probabilities; unknown probabilities cannot form EV."""
    for key in ("top3", "top_score_candidates"):
        for candidate in pred.get(key, []) or []:
            sc, probability = _v2_candidate_score_prob(candidate)
            if sc == score:
                return _clip(probability / 100.0, 0.0, 1.0)
    return 0.0


def _bet_goal_band_main(pred: Dict[str, Any]) -> Optional[int]:
    gb = str(pred.get("goal_band", "")).strip()
    # goal_band 形如 "0-1/2/3/4+" 或单值；取 predicted_score 总进球更稳
    ps = str(pred.get("predicted_score", ""))
    tot = _score_total(ps)
    if tot is not None:
        return tot
    for tok in ("4", "3", "2", "1", "0"):
        if tok in gb:
            return int(tok)
    return None


def _build_bet_candidates(pred: Dict[str, Any], odds_map: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
    """生成候选腿 + p_model + ev_ratio。返回未分配金额的 leg 列表。"""
    legs: List[Dict[str, Any]] = []
    final_dir = str(pred.get("final_direction", "")).lower()
    dprobs = pred.get("direction_probs") if isinstance(pred.get("direction_probs"), dict) else {}
    predicted_score = str(pred.get("predicted_score", ""))

    def add(market: str, selection: str, odds: float, p_model: float, label: str, reason: str) -> None:
        if odds <= 1.01 or p_model <= 0:
            return
        ev = p_model * (odds - 1.0) - (1.0 - p_model)
        legs.append({
            "market": market,
            "selection": selection,
            "label": label,
            "odds": round(odds, 2),
            "p_model": round(p_model, 3),
            "ev_ratio": round(ev, 3),
            "reason": reason,
        })

    # 1) 正确比分：top3 + predicted_score + score_elimination_audit keep
    cs_odds = odds_map.get("correct_score", {})
    seen_scores = set()
    if cs_odds:
        elim = pred.get("score_elimination_audit") if isinstance(pred.get("score_elimination_audit"), dict) else {}
        cand_scores: List[str] = []
        if predicted_score:
            cand_scores.append(predicted_score)
        for t in (pred.get("top3") or []):
            if isinstance(t, dict) and t.get("score"):
                cand_scores.append(str(t.get("score")))
        for sc_key, verdict in elim.items():
            if isinstance(verdict, str) and verdict.strip().startswith("keep") and sc_key in cs_odds:
                cand_scores.append(sc_key)
        for sc in cand_scores:
            if sc in seen_scores or sc not in cs_odds:
                continue
            seen_scores.add(sc)
            p = _bet_p_model_for_score(pred, sc)
            tag = "主选比分" if sc == predicted_score else "候选比分"
            add("correct_score", sc, cs_odds[sc], p, f"比分 {_bet_score_zh(sc)}",
                f"{tag}，赔率{cs_odds[sc]:.2f}，模型命中估计{p*100:.0f}%")

    # 2) 胜平负
    onex2 = odds_map.get("one_x_two", {})
    if onex2 and final_dir in onex2:
        p = _clip(_f(dprobs.get(final_dir), 0.0) / 100.0, 0.0, 0.95)
        zh = {"home": "主胜", "draw": "平局", "away": "客胜"}.get(final_dir, final_dir)
        add("one_x_two", final_dir, onex2[final_dir], p, zh,
            f"终审方向{zh}，胜平负赔率{onex2[final_dir]:.2f}，方向概率{p*100:.0f}%")

    # Other markets require explicit model probabilities, never fixed constants.
    market_probs = pred.get("market_probs", {})
    for market in ("total_goals", "over_under", "half_full"):
        probs = market_probs.get(market, {}) if isinstance(market_probs, dict) else {}
        for selection, odds in odds_map.get(market, {}).items():
            probability = _clip(_f(probs.get(selection), 0), 0, 100) / 100.0
            add(market, selection, odds, probability, selection, "模型明确给出的市场概率")
    return legs


def _bet_round_stake(x: float) -> int:
    """向下取整到 BET_RECO_STAKE_STEP 的倍数。"""
    return int(x // BET_RECO_STAKE_STEP) * BET_RECO_STAKE_STEP


def _allocate_budget(legs: List[Dict[str, Any]], budget: int, min_stake: int, weight_key: str) -> List[Dict[str, Any]]:
    """预算分配：按 weight_key 加权→单注下限钳制→取整到步长→余额补给最高权重腿。
    会就地砍掉无法满足 min_stake 的最弱腿。返回带 stake/potential_payout 的腿列表。"""
    if not legs:
        return []
    work = [dict(l) for l in legs]
    # 权重(截断为正)
    def w_of(l: Dict[str, Any]) -> float:
        return max(_f(l.get(weight_key), 0.0), 0.01)

    # 最多容纳腿数
    max_legs = budget // min_stake
    # 按权重降序，超出容量先砍最弱
    work.sort(key=w_of, reverse=True)
    if len(work) > max_legs:
        work = work[:max_legs]

    while work:
        total_w = sum(w_of(l) for l in work)
        if total_w <= 0:
            break
        # 初始分配
        raw = [budget * w_of(l) / total_w for l in work]
        # 若最小分配 < min_stake，砍掉权重最弱腿后重算
        min_idx = min(range(len(work)), key=lambda i: raw[i])
        if raw[min_idx] < min_stake and len(work) > 1:
            del work[min_idx]
            continue
        # 取整到步长
        stakes = [max(_bet_round_stake(r), min_stake) for r in raw]
        # 确保不超预算：从最低权重腿往下削
        total = sum(stakes)
        order_low = sorted(range(len(work)), key=lambda i: w_of(work[i]))
        gi = 0
        while total > budget and gi < len(order_low):
            i = order_low[gi]
            if stakes[i] - BET_RECO_STAKE_STEP >= min_stake:
                stakes[i] -= BET_RECO_STAKE_STEP
                total -= BET_RECO_STAKE_STEP
            else:
                gi += 1
        if total > budget and len(work) > 1:
            # 仍超：砍最弱腿重算
            del work[order_low[0]]
            continue
        # 余额补给最高权重腿（取整步长）
        remain = budget - sum(stakes)
        if remain >= BET_RECO_STAKE_STEP:
            best_i = max(range(len(work)), key=lambda i: w_of(work[i]))
            stakes[best_i] += _bet_round_stake(remain)
        for l, s in zip(work, stakes):
            l["stake"] = int(s)
            l["potential_payout"] = round(s * _f(l.get("odds"), 0.0), 1)
        return work
    return []


def _bet_combo_expected_return(legs: List[Dict[str, Any]]) -> float:
    """组合期望返还 = Σ stake_i * odds_i * p_model_i（腿间独立近似）。"""
    return round(sum(_f(l.get("stake")) * _f(l.get("odds")) * _f(l.get("p_model")) for l in legs), 1)


def _apply_bet_recommendation_gate(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """主入口：组装 steady/aggressive 两套组合，写入 pred["bet_recommendation"]。
    只新增字段，不改任何终审判断。"""
    reco = pred.get("recommendation") if isinstance(pred.get("recommendation"), dict) else {}
    bet_action = str(reco.get("bet_action", "")).lower()

    base = {
        "available": True,
        "per_match_budget": BET_RECO_BUDGET,
        "min_stake": BET_RECO_MIN_STAKE,
        "disclaimer": BET_RECO_DISCLAIMER,
        "default_view": "aggressive",
        "no_bet": False,
        "no_bet_reason": "",
        "version": "bet_reco_v1",
    }

    # 终审不建议下注：两套都置空
    if bet_action in BET_RECO_NO_BET_ACTIONS or not bool(reco.get("is_recommended", True)):
        base["no_bet"] = True
        base["no_bet_reason"] = f"终审推荐为 {bet_action or '不推荐'}，本场不建议下注"
        base["steady"] = {"total_stake": 0, "expected_return": 0.0, "reason": base["no_bet_reason"], "legs": []}
        base["aggressive"] = {"total_stake": 0, "expected_return": 0.0, "reason": base["no_bet_reason"], "legs": []}
        pred["bet_recommendation"] = base
        return pred

    odds_map = _extract_market_odds(match_obj)
    if not odds_map:
        base["available"] = False
        base["no_bet"] = True
        base["no_bet_reason"] = "无可用盘口赔率字段，无法生成下注推荐"
        base["steady"] = {"total_stake": 0, "expected_return": 0.0, "reason": base["no_bet_reason"], "legs": []}
        base["aggressive"] = {"total_stake": 0, "expected_return": 0.0, "reason": base["no_bet_reason"], "legs": []}
        pred["bet_recommendation"] = base
        return pred

    all_legs = _build_bet_candidates(pred, odds_map)

    # 稳健：p_model≥0.35 且 ev_ratio≥-0.05，排除高赔长尾 odds>8
    steady_pool = [l for l in all_legs if _f(l.get("p_model")) >= 0.35 and _f(l.get("ev_ratio")) >= -0.05 and _f(l.get("odds")) <= 8.0]
    steady_pool.sort(key=lambda l: _f(l.get("p_model")), reverse=True)
    steady_pool = steady_pool[:3]
    steady_legs = _allocate_budget(steady_pool, BET_RECO_BUDGET, BET_RECO_MIN_STAKE, "p_model")

    # 激进：ev_ratio>0，允许高赔长尾
    agg_pool = [l for l in all_legs if _f(l.get("ev_ratio")) > 0]
    agg_pool.sort(key=lambda l: _f(l.get("ev_ratio")), reverse=True)
    agg_pool = agg_pool[:4]
    agg_legs = _allocate_budget(agg_pool, BET_RECO_BUDGET, BET_RECO_MIN_STAKE, "ev_ratio")

    if steady_legs:
        base["steady"] = {
            "total_stake": int(sum(_i(l.get("stake")) for l in steady_legs)),
            "expected_return": _bet_combo_expected_return(steady_legs),
            "reason": "稳健组合：命中率优先，选模型概率较高且非高赔长尾的标的，控制波动。",
            "legs": steady_legs,
        }
    else:
        base["steady"] = {"total_stake": 0, "expected_return": 0.0, "reason": "无满足稳健条件(命中率≥35%且非高赔长尾)的标的。", "legs": []}

    if agg_legs:
        base["aggressive"] = {
            "total_stake": int(sum(_i(l.get("stake")) for l in agg_legs)),
            "expected_return": _bet_combo_expected_return(agg_legs),
            "reason": "激进组合：期望值优先，纳入正期望的高赔标的(含大比分长尾)，追求收益最大化，命中率较低。",
            "legs": agg_legs,
        }
    else:
        base["aggressive"] = {"total_stake": 0, "expected_return": 0.0, "reason": "无正期望值标的，激进组合空仓。", "legs": []}

    # 若激进空但稳健有，默认视图回退稳健
    if not agg_legs and steady_legs:
        base["default_view"] = "steady"

    pred["bet_recommendation"] = base
    return pred


def _apply_low_confidence_draw_guard(pred: Dict[str, Any]) -> Dict[str, Any]:
    """Fix3 (复用硬闸): 低信心平局预测降为 observe，不计入实单。

    触发：final_direction==draw 且平局信心 < 45。
    依据：本次唯一方向翻车(土耳其 conf=41 戦1-1→实0-1)落在此档。
    与现有 _apply_direction_candidate_consistency_gate 同风格，调用 _cap_to_observe。
    """
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    if str(pred.get("final_direction", "")) != "draw":
        return pred
    draw_conf = _direction_probability_for(pred, "draw")
    if draw_conf < 45.0:
        _cap_to_observe(pred, f"low_confidence_draw_observe:conf={draw_conf:.0f}<45", "C")
    return pred


def _sync_gate_with_bet_action(pred: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    action = str(rec.get("bet_action") or "").lower()
    if action and action not in BETTABLE_ACTIONS:
        was_recommended = pred.get('recommend_gate_pass') or rec.get('is_recommended')
        rec["is_recommended"] = False
        pred["recommend_gate_pass"] = False
        reasons = pred.setdefault("recommend_gate_reasons", [])
        if not isinstance(reasons, list):
            reasons = [str(reasons)] if reasons else []
            pred["recommend_gate_reasons"] = reasons
        reasons.append("gate_action_not_bettable")
        pred["recommend_gate_reasons"] = list(dict.fromkeys(reasons))
        if was_recommended:
            record_gate(pred, 'bet_action', 'gate_action_not_bettable')
    return pred


def protocol_downgrade_recommendation_only(pred: Dict[str, Any]) -> Dict[str, Any]:
    """
    v20.6: no longer locally caps AI recommendation tiers from component heuristics.
    This layer only records protocol risk hints and lets the AI final referee own
    tier / is_recommended / bet_confidence. Hard local football decisions were
    moved out of the main path to avoid becoming a fourth pseudo-referee.
    """
    if not isinstance(pred, dict):
        return pred
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    comps = pred.get("recommendation_components", {}) if isinstance(pred.get("recommendation_components"), dict) else {}
    reasons: List[str] = []

    if _f(comps.get("score_cluster_strength"), 0) < 55:
        reasons.append("score_cluster_strength_below_55")
    if _f(comps.get("sharp_alignment"), 0) < 40 and _f(comps.get("direction_edge"), 0) < 70:
        reasons.append("sharp_alignment_low_and_direction_edge_not_strong")
    if _f(comps.get("web_source_quality"), 0) <= 0 and any(k in str(pred.get("reason", "")) for k in ["伤停", "首发", "战意", "体能"]):
        reasons.append("reason_uses_context_without_verified_web_sources")
    if _f(comps.get("direction_edge"), 0) < 55:
        reasons.append("direction_edge_below_55")

    if reasons:
        pred.setdefault("protocol_risk_hints", []).extend(reasons)
        pred["protocol_risk_hints"] = list(dict.fromkeys(str(x) for x in pred.get("protocol_risk_hints", []) if str(x).strip()))[:24]
        pred.setdefault("validation_warnings", []).extend([f"protocol_risk_hint:{r}" for r in reasons])
        pred["validation_warnings"] = list(dict.fromkeys(str(x) for x in pred.get("validation_warnings", []) if str(x).strip()))[:80]

    tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    rec["tier"] = tier if tier in {"S", "A", "B", "C", "D"} else "D"
    pred["recommendation_tier"] = rec["tier"]
    pred["recommend_gate_pass"] = bool(rec.get("is_recommended", False)) and _min_tier_ok(rec["tier"])
    return pred


TAIL_RISK_PROTECTION_SCORES = ["1-2", "2-2", "2-3"]


TAIL_RISK_DOWNGRADE_REASON = "Weak home favorite with BTTS tail risk"


TWO_ONE_NO_BET_REASON = "2-1 home score blocked by draw/away/tail risk hard gate"


DEEP_FAVORITE_LOOSE_EURO_GUARD_REASON = "deep favorite handicap strengthened while 1x2 favorite price remains loose; protect 1-1/one-goal paths"


def _normalize_risk_score_candidates(value: Any) -> List[Dict[str, Any]]:
    rows = value if isinstance(value, list) else []
    out: List[Dict[str, Any]] = []
    seen = set()
    for cand in rows[:12]:
        sc = _score_from_candidate(cand)
        if _parse_score(sc)[0] is None or sc in seen:
            continue
        seen.add(sc)
        if isinstance(cand, dict):
            risk_type = str(cand.get("risk_type", cand.get("type", "ai_supplied_tail_risk")))[:120]
            reason = str(cand.get("reason", cand.get("logic", cand.get("explanation", ""))))[:900]
            prob = cand.get("prob", cand.get("probability", cand.get("pct", None)))
        else:
            risk_type = "ai_supplied_tail_risk"
            reason = ""
            prob = None
        row = {"score": sc, "risk_type": risk_type, "reason": reason}
        if prob is not None:
            row["prob"] = _prob_to_float(prob)
        out.append(row)
    return out


def _append_risk_candidate(candidates: List[Dict[str, Any]], score: str, risk_type: str, reason: str) -> None:
    if any(c.get("score") == score for c in candidates):
        return
    candidates.append({"score": score, "risk_type": risk_type, "reason": reason})


def _listify_strs(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(v)[:160] for v in value if str(v).strip()]
    if value in (None, "", {}, []):
        return []
    return [str(value)[:160]]


def _deep_favorite_guard_side(match_obj: Dict[str, Any]) -> Tuple[str, float, float]:
    sp_home = _f(match_obj.get("sp_home", match_obj.get("win")), 0.0)
    sp_away = _f(match_obj.get("sp_away", match_obj.get("lose")), 0.0)
    if sp_home > 1.01 and (sp_away <= 1.01 or sp_home < sp_away):
        return "home", sp_home, sp_away
    if sp_away > 1.01 and (sp_home <= 1.01 or sp_away < sp_home):
        return "away", sp_away, sp_home
    return "", 0.0, 0.0


def _deep_favorite_loose_euro_guard_trigger(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    side, fav_odds, dog_odds = _deep_favorite_guard_side(match_obj)
    if side not in {"home", "away"}:
        return {"triggered": False}
    line = _parse_handicap_value(match_obj.get("give_ball", match_obj.get("handicap", match_obj.get("rq", ""))))
    if line is None or abs(line) < 1.5:
        return {"triggered": False}
    line_side = "home" if line > 0 else "away" if line < 0 else ""
    if line_side and line_side != side:
        return {"triggered": False}
    sp_draw = _f(match_obj.get("sp_draw", match_obj.get("same")), 0.0)
    s11 = _f(match_obj.get("s11"), 0.0)
    loose_favorite_price = 1.23 <= fav_odds <= 1.55
    draw_live = (3.60 <= sp_draw <= 5.30) or (0 < s11 <= 8.0)
    if not (loose_favorite_price and draw_live):
        return {"triggered": False}
    return {
        "triggered": True,
        "favorite_side": side,
        "favorite_odds": fav_odds,
        "underdog_odds": dog_odds,
        "draw_odds": sp_draw,
        "handicap_line": line,
        "one_one_odds": s11,
    }


def apply_deep_favorite_loose_euro_guard(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Surface Qatar-Switzerland style 1-1 upset risk without changing final score/direction."""
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    trigger = _deep_favorite_loose_euro_guard_trigger(match_obj)
    if not trigger.get("triggered"):
        return pred
    side = str(trigger.get("favorite_side", ""))
    if pred.get("final_direction") != side:
        return pred

    candidates = _normalize_risk_score_candidates(pred.get("risk_score_candidates", []))
    if side == "away":
        add_scores = ["1-1", "0-1", "1-2"]
    else:
        add_scores = ["1-1", "1-0", "2-1"]
    for sc in add_scores:
        _append_risk_candidate(candidates, sc, "deep_favorite_loose_euro_draw_guard", DEEP_FAVORITE_LOOSE_EURO_GUARD_REASON)
    pred["risk_score_candidates"] = candidates[:12]
    _add_unique_tail_flags(pred, "deep_favorite_loose_euro_draw_guard", "protect_1_1_and_one_goal_win_paths")

    pred.setdefault("deep_favorite_loose_euro_audit", {}).update(trigger)
    pred.setdefault("validation_warnings", []).append("deep_favorite_loose_euro_guard_applied")
    _cap_recommendation_tier(pred, "C", "deep_favorite_loose_euro_guard", "deep_favorite_loose_euro_draw_guard")
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec
    rec["risk_level"] = "high"
    old_conf = int(_clip(_f(rec.get("bet_confidence", pred.get("confidence", 0)), 0), 0, 100))
    rec.setdefault("original_bet_confidence", old_conf)
    rec["risk_adjusted_bet_confidence"] = min(old_conf, 54)
    rec["display_bet_confidence"] = min(old_conf, 54)
    pred["risk_adjusted_confidence"] = min(int(_clip(_f(pred.get("confidence", old_conf), 0), 0, 100)), 54)
    pred["display_confidence"] = pred["risk_adjusted_confidence"]
    pred["confidence_downgrade_reason"] = DEEP_FAVORITE_LOOSE_EURO_GUARD_REASON
    pred.setdefault("recommend_gate_reasons", []).append("deep_favorite_loose_euro_guard")
    pred.setdefault("recommendation_downgrade_reasons", []).append("deep_favorite_loose_euro_guard")
    pred["validation_warnings"] = list(dict.fromkeys(str(x) for x in pred.get("validation_warnings", []) if str(x).strip()))[:80]
    pred["recommend_gate_reasons"] = list(dict.fromkeys(str(x) for x in pred.get("recommend_gate_reasons", []) if str(x).strip()))[:80]
    return pred


def _raw_btts_yes_signal(row: Dict[str, Any], raw_item: Dict[str, Any]) -> bool:
    if str(row.get("btts", "")).strip().lower() == "yes":
        return True
    for v in [raw_item.get("btts"), raw_item.get("btts_likelihood")]:
        if str(v).strip().lower() in {"yes", "y", "true", "是", "双方进球"}:
            return True
    ctx = raw_item.get("contextual_logic") if isinstance(raw_item.get("contextual_logic"), dict) else {}
    if str(ctx.get("btts_likelihood", "")).strip().lower() in {"yes", "y", "true", "是", "双方进球"}:
        return True
    return False


def _extract_prob_map_0_100(value: Any) -> Dict[str, float]:
    normalized = _normalize_direction_probs({"direction_probs": value})
    return {} if normalized.get("_synthetic_probs") else {k: normalized[k] for k in ("home", "draw", "away")}


def _candidate_score_prob(cand: Dict[str, Any]) -> float:
    if not isinstance(cand, dict):
        return 0.0
    for key in ["prob", "probability", "pct", "percent", "score_prob"]:
        if key in cand:
            return _prob_to_float(cand.get(key)) or 0.0
    return 0.0


def _collect_score_candidates_for_gate(pred: Dict[str, Any], raw_item: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for source_name, container in [
        ("top3", pred.get("top3")),
        ("top_score_candidates", pred.get("top_score_candidates")),
        ("risk_score_candidates", pred.get("risk_score_candidates")),
        ("candidate_scores", pred.get("candidate_scores")),
        ("raw_top3", raw_item.get("top3")),
        ("raw_candidate_scores", raw_item.get("candidate_scores")),
        ("raw_risk_score_candidates", raw_item.get("risk_score_candidates")),
    ]:
        if not isinstance(container, list):
            continue
        for cand in container:
            if isinstance(cand, (list, tuple)) and len(cand) >= 2:
                cand = {"score": cand[0], "prob": cand[1]}
            if not isinstance(cand, dict):
                continue
            score = _score_from_candidate(cand)
            if not score:
                score = str(cand.get("score", "")).strip()
            if not score:
                continue
            rows.append({
                "score": score,
                "prob": _candidate_score_prob(cand),
                "source": source_name,
                "risk_type": cand.get("risk_type", cand.get("type", "")),
            })
    return rows


def apply_two_one_home_hard_no_bet_gate(pred: Dict[str, Any]) -> Dict[str, Any]:
    """Hard recommendation gate for fragile home 2-1 calls; never changes score/direction."""
    if not isinstance(pred, dict):
        return pred
    if pred.get("final_direction") != "home" or _score_from_candidate(pred.get("predicted_score")) != "2-1":
        return pred

    raw_item = pred.get("raw_item", {}) if isinstance(pred.get("raw_item"), dict) else {}
    probs = _extract_prob_map_0_100(pred.get("direction_probs")) or {
        "home": _f(pred.get("home_win_pct"), 0.0),
        "draw": _f(pred.get("draw_pct"), 0.0),
        "away": _f(pred.get("away_win_pct"), 0.0),
    }
    home_pct = _f(probs.get("home"), 0.0)
    draw_pct = _f(probs.get("draw"), 0.0)
    away_pct = _f(probs.get("away"), 0.0)
    non_home_pct = draw_pct + away_pct

    # v20.7 P0 去污: matrix_*(泊松出身)已删除,2-1 硬闸不再读任何泊松字段。

    candidates = _collect_score_candidates_for_gate(pred, raw_item)
    risk_scores = {c["score"] for c in candidates if c.get("score")}
    # Candidate tail probability is reserved for explicit AI risk/candidate lists.
    # Matrix top-score distributions are handled separately through matrix flags
    # and direction probabilities; summing all matrix away/draw top scores here
    # can incorrectly turn a clean strong-home 2-1 into NO_BET simply because a
    # calibrated probability distribution contains normal low-probability tails.
    away_tail_prob = sum(_f(c.get("prob"), 0.0) for c in candidates if _score_direction(c.get("score")) == "away")
    draw_tail_prob = sum(_f(c.get("prob"), 0.0) for c in candidates if _score_direction(c.get("score")) == "draw")
    tail_scores_present = bool({"1-2", "2-2", "2-3", "3-2"} & risk_scores)
    btts_or_tail = _raw_btts_yes_signal(pred, raw_item) or str(pred.get("btts", "")).lower() == "yes" or tail_scores_present

    reasons: List[str] = []
    if home_pct and home_pct <= 52.0 and away_pct >= 23.0 and btts_or_tail:
        reasons.append("weak_home_2_1_btts_away_pct_gate")
    if home_pct and non_home_pct >= 47.0 and btts_or_tail:
        reasons.append("non_home_mass_too_high_for_home_2_1")
    if draw_pct >= 29.0 or away_pct >= 26.0:
        reasons.append("draw_or_away_probability_too_high_for_home_2_1")
    # v20.7 P0 去污: 移除泊松 matrix_flags/draw/away 驱动的 NO_BET 判定,2-1 硬闸仅由 AI 概率与显式候选尾部驱动。
    if away_tail_prob >= 16.0 or draw_tail_prob >= 18.0:
        reasons.append("candidate_tail_probability_too_high")
    if tail_scores_present and (away_pct >= 22.0 or draw_pct >= 26.0):
        reasons.append("explicit_1_2_2_2_2_3_tail_present")

    if not reasons:
        return pred

    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec
    rec["tier"] = "D"
    rec["is_recommended"] = False
    original_bet_confidence = int(_clip(_f(rec.get("bet_confidence", pred.get("confidence", 0)), 0), 0, 100))
    rec.setdefault("original_bet_confidence", original_bet_confidence)
    rec["risk_adjusted_bet_confidence"] = min(original_bet_confidence, 49)
    rec["display_bet_confidence"] = min(original_bet_confidence, 49)
    rec["risk_level"] = "high"
    tags = rec.get("risk_tags", [])
    if not isinstance(tags, list):
        tags = [str(tags)] if tags else []
    tags.extend(["two_one_home_hard_no_bet", *reasons])
    rec["risk_tags"] = list(dict.fromkeys(str(x) for x in tags if str(x).strip()))[:20]

    pred["recommendation_tier"] = "D"
    pred["recommend_gate_pass"] = False
    gate_reasons = pred.get("recommend_gate_reasons", [])
    if not isinstance(gate_reasons, list):
        gate_reasons = [str(gate_reasons)] if gate_reasons else []
    gate_reasons.extend([TWO_ONE_NO_BET_REASON, *reasons])
    pred["recommend_gate_reasons"] = list(dict.fromkeys(str(x) for x in gate_reasons if str(x).strip()))[:24]
    pred["direction_tier"] = "D"
    pred["score_tier"] = "D"
    original_confidence = int(_clip(_f(pred.get("confidence", rec.get("bet_confidence", 0)), 0), 0, 100))
    pred.setdefault("original_confidence", original_confidence)
    pred["risk_adjusted_confidence"] = min(original_confidence, 49)
    pred["display_confidence"] = min(original_confidence, 49)
    pred["confidence_downgrade_reason"] = TWO_ONE_NO_BET_REASON
    pred["no_bet_reason"] = TWO_ONE_NO_BET_REASON + ": " + ",".join(reasons)
    rec['bet_action'] = 'no_bet'
    record_gate(pred, 'two_one_home_hard_no_bet', pred['no_bet_reason'], 'D')
    pred["sub50_tiebreaker_warning"] = bool(home_pct <= 52.0 or non_home_pct >= 47.0)
    pred.setdefault("recommendation_downgrade_reasons", []).extend(["two_one_home_hard_no_bet", *reasons])
    pred.setdefault("validation_warnings", []).extend(["two_one_home_hard_no_bet_gate_applied", *reasons])
    pred["validation_warnings"] = list(dict.fromkeys(pred.get("validation_warnings", [])))
    return pred


def _contains_tail_risk_signal(row: Dict[str, Any], raw_item: Dict[str, Any], risk_candidates: List[Dict[str, Any]]) -> bool:
    if str(row.get("goal_band", "")).strip() == "4+":
        return True
    scores = {c.get("score") for c in risk_candidates if isinstance(c, dict)}
    scores.update(c.get("score") for c in row.get("top3", []) if isinstance(c, dict))
    for key in ["candidate_scores", "top3", "risk_score_candidates"]:
        for cand in raw_item.get(key, []) if isinstance(raw_item.get(key), list) else []:
            sc = _score_from_candidate(cand)
            if sc:
                scores.add(sc)
    if any(sc in {"2-2", "2-3", "3-2"} for sc in scores):
        return True
    text = _json_compact({
        "tail_risk_flags": raw_item.get("tail_risk_flags"),
        "risk_tags": _as_dict(raw_item.get("recommendation")).get("risk_tags"),
        "reason": raw_item.get("reason"),
        "score_cluster_audit": raw_item.get("score_cluster_audit"),
    }, 3000).lower()
    return any(token in text for token in ["4+", "high_btts", "tail", "尾部", "高比分", "2-3"])


def apply_weak_home_tail_risk_protection(row: Dict[str, Any]) -> Dict[str, Any]:
    """Protocol-level risk display/downgrade; never changes final_direction or predicted_score."""
    if not isinstance(row, dict):
        return row
    raw_item = row.get("raw_item", {}) if isinstance(row.get("raw_item"), dict) else {}
    risk_candidates = _normalize_risk_score_candidates(raw_item.get("risk_score_candidates", row.get("risk_score_candidates", [])))
    tail_flags = _listify_strs(raw_item.get("tail_risk_flags", row.get("tail_risk_flags", [])))

    probs = row.get("direction_probs", {}) if isinstance(row.get("direction_probs"), dict) else {}
    home_pct = _f(probs.get("home"), 0.0)
    away_pct = _f(probs.get("away"), 0.0)
    btts_or_tail = _raw_btts_yes_signal(row, raw_item) or _contains_tail_risk_signal(row, raw_item, risk_candidates)
    weak_home_tail = (
        row.get("final_direction") == "home"
        and home_pct <= 52.0
        and away_pct >= 23.0
        and btts_or_tail
        and str(row.get("league", "")).lower() not in {"美职", "mls", "美职联"}
    )

    if weak_home_tail:
        for sc in TAIL_RISK_PROTECTION_SCORES:
            _append_risk_candidate(
                risk_candidates,
                sc,
                "weak_home_favorite_btts_tail",
                "home_win_pct<=52 and away_win_pct>=23 with BTTS/tail risk; keep away fight-back and 4+ draw/away tails visible",
            )
        tail_flags.extend([
            "weak_home_favorite_btts_tail",
            "away_win_not_negligible",
            "protect_1_2_2_2_2_3_tail",
        ])
        rec = row.setdefault("recommendation", {}) if isinstance(row.get("recommendation"), dict) else {}
        if not isinstance(row.get("recommendation"), dict):
            row["recommendation"] = rec
        old_conf = int(_clip(_f(rec.get("bet_confidence", 0), 0), 0, 100))
        if old_conf >= 70:
            rec.setdefault("original_bet_confidence", old_conf)
            rec["risk_adjusted_bet_confidence"] = min(old_conf, 60)
            rec["display_bet_confidence"] = min(old_conf, 60)
            row["confidence_downgrade_reason"] = TAIL_RISK_DOWNGRADE_REASON
        elif raw_item.get("confidence_downgrade_reason"):
            row["confidence_downgrade_reason"] = str(raw_item.get("confidence_downgrade_reason"))[:300]
        else:
            row.setdefault("confidence_downgrade_reason", "")
        risk_tags = rec.get("risk_tags", [])
        if not isinstance(risk_tags, list):
            risk_tags = [str(risk_tags)] if risk_tags else []
        risk_tags.extend(["weak_home_favorite_btts_tail", "away_fightback_tail"])
        rec["risk_tags"] = list(dict.fromkeys(str(x) for x in risk_tags if str(x).strip()))[:12]
        if home_pct <= 50.0 or away_pct >= 24.0:
            rec["tier"] = "D"
            rec["is_recommended"] = False
            rec.setdefault("original_bet_confidence", old_conf)
            risk_conf = min(int(_clip(_f(rec.get("bet_confidence", old_conf), 0), 0, 100)), 49)
            rec["risk_adjusted_bet_confidence"] = risk_conf
            rec["display_bet_confidence"] = risk_conf
            rec["risk_level"] = "high"
            row["confidence_downgrade_reason"] = TWO_ONE_NO_BET_REASON
            row.setdefault("recommendation_downgrade_reasons", []).append("weak_home_tail_forced_no_bet")
            row.setdefault("validation_warnings", []).append("weak_home_tail_forced_no_bet")
            rec['bet_action'] = 'no_bet'
            row['recommend_gate_pass'] = False
            record_gate(row, 'weak_home_tail', TAIL_RISK_DOWNGRADE_REASON, 'D')
        elif rec.get("risk_level") in (None, "", "low"):
            rec["risk_level"] = "medium"
        row.setdefault("validation_warnings", []).append("weak_home_favorite_btts_tail_protection_applied")
    else:
        row["confidence_downgrade_reason"] = str(raw_item.get("confidence_downgrade_reason", row.get("confidence_downgrade_reason", "")))[:300]

    row["risk_score_candidates"] = risk_candidates[:12]
    row["tail_risk_flags"] = list(dict.fromkeys(tail_flags))[:20]
    row["validation_warnings"] = list(dict.fromkeys(row.get("validation_warnings", [])))
    return row


PREMATCH_V2_VERSION = "v20.4_pre_match_factor_gate"


LEAGUE_DNA_PROFILES = {
    # 友谊赛/热身赛不是常规联赛：方向可读但比分极脆，低赔强队常带公众入口属性。
    # 本地只做读盘先验与风险展示，不改 AI 终审方向/比分。
    "国际友谊": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 1, "notes": "国际友谊赛/热身赛高方差练兵窗口：压低零封与大胜想象，保留1-1/2-2与客队进球路径"},
    "国际赛": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 1, "notes": "国际比赛日前后热身属性强，低赔/名气强队不是稳态实力确认，比分需防BTTS和平局尾部"},
    "友谊": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 1, "notes": "友谊赛高换人/试阵/保护主力，零封与大胜路径默认脆弱"},
    "热身": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 1, "notes": "热身赛高方差，强队低赔需当公众入口复核，不直接当精选确认"},
    "friendly": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 1, "notes": "Friendly context: high variance, rotation and BTTS/draw tails; cap clean-sheet and heavy-favorite imagination"},
    "德甲": {"volatility": "high", "draw_risk": "medium", "btts": "high", "away_penalty": 1, "notes": "高节奏/高BTTS/末段波动，客胜与小胜比分需降权复核"},
    "瑞超": {"volatility": "medium", "draw_risk": "high", "btts": "medium", "away_penalty": 1, "notes": "北欧联赛平局与1球差较多，弱优势必须防1-1/2-2"},
    "芬超": {"volatility": "medium", "draw_risk": "high", "btts": "medium", "away_penalty": 1, "notes": "低比分和平局权重偏高，客胜需市场确认"},
    "挪超": {"volatility": "high", "draw_risk": "medium", "btts": "high", "away_penalty": 1, "notes": "节奏与大球尾部较强，比分需用簇而非单点"},
    "美职": {"volatility": "high", "draw_risk": "high", "btts": "high", "away_penalty": 2, "notes": "主客差/旅行/反转波动大，客胜默认高风险"},
    "葡超": {"volatility": "medium", "draw_risk": "medium", "btts": "medium", "away_penalty": 0, "notes": "强弱分化明显，但中下游/保级题材需防平"},
    "世界杯": {"volatility": "medium", "draw_risk": "high", "btts": "low", "away_penalty": 0, "neutral_venue": True, "notes": "世界杯=中立场淘汰赛足球：当前小组赛已结束，默认按90分钟淘汰赛读盘；平局/加时/点球、慢热、低位防反和领先后控场权重上升；比分用簇不用单点，强弱错配仍需防0封脆弱与诱盘"},
}


def _tier_cap_value(tier: str) -> int:
    return {"S": 5, "A": 4, "B": 3, "C": 2, "D": 1}.get(str(tier).upper(), 1)


def _cap_recommendation_tier(pred: Dict[str, Any], max_tier: str, reason: str, tag: str = "") -> None:
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec
    cur = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    max_tier = str(max_tier).upper()
    if _tier_cap_value(cur) > _tier_cap_value(max_tier):
        rec["tier"] = max_tier
        pred["recommendation_tier"] = max_tier
        pred.setdefault("recommendation_downgrade_reasons", []).append(reason)
    else:
        rec["tier"] = cur if cur in {"S", "A", "B", "C", "D"} else "D"
        pred["recommendation_tier"] = rec["tier"]
    if tag:
        tags = rec.get("risk_tags", [])
        if not isinstance(tags, list):
            tags = [str(tags)] if tags else []
        tags.append(tag)
        rec["risk_tags"] = list(dict.fromkeys(str(x) for x in tags if str(x).strip()))[:24]
    if rec.get("tier") not in {"S", "A", "B"}:
        rec["is_recommended"] = False
        pred["recommend_gate_pass"] = False
        pred.setdefault("recommend_gate_reasons", []).append(reason)
    else:
        rec["is_recommended"] = bool(rec.get("is_recommended", True))
    if cur != rec['tier'] or rec['tier'] in ('C','D'):
        record_gate(pred, reason, reason, max_tier)


def _league_dna_profile(league: str) -> Dict[str, Any]:
    league_s = str(league or "")
    league_l = league_s.lower()
    friendly_tokens = ["国际友谊", "国际赛", "友谊", "热身", "friendly"]
    if any(t.lower() in league_l for t in friendly_tokens):
        profile = LEAGUE_DNA_PROFILES.get("国际友谊", {})
        return {"key": "friendly_context", **profile}
    for key, profile in LEAGUE_DNA_PROFILES.items():
        if key in league_s or key.lower() in league_l:
            return {"key": key, **profile}
    if any(x in league_s for x in ["杯", "Cup", "欧冠", "欧联", "亚冠", "世俱杯"]):
        return {"key": "cup_or_cross_context", "volatility": "high", "draw_risk": "medium", "btts": "medium", "away_penalty": 1, "notes": "杯赛/跨赛制比赛轮换、战意、旅行和首发不确定性更高"}
    return {"key": "generic", "volatility": "medium", "draw_risk": "medium", "btts": "medium", "away_penalty": 0, "notes": "未配置专属联赛DNA，按通用风险处理"}


def _has_confirmed_web_or_lineup(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Tuple[bool, bool]:
    web = pred.get("web_research", {}) if isinstance(pred.get("web_research"), dict) else {}
    web_used = bool(web.get("used")) and bool(web.get("sources"))
    dq = pred.get("data_quality", {}) if isinstance(pred.get("data_quality"), dict) else {}
    text = _json_compact({"data_quality": dq, "information": match_obj.get("information"), "intelligence": match_obj.get("intelligence")}, 3000).lower()
    lineup_tokens = ["official_lineup", "confirmed_lineup", "lineup_confirmed", "首发已确认", "官方首发"]
    lineup_confirmed = any(t.lower() in text for t in lineup_tokens)
    return web_used, lineup_confirmed


def _draw_cluster_present(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> bool:
    scores = set()
    for key in ["top_score_candidates", "unified_matrix_top_scores", "top3", "risk_score_candidates"]:
        rows = pred.get(key, [])
        if isinstance(rows, list):
            for x in rows[:12]:
                if isinstance(x, dict):
                    sc = _score_from_candidate(x.get("score", x))
                elif isinstance(x, (list, tuple)) and x:
                    sc = _score_from_candidate(x[0])
                else:
                    sc = _score_from_candidate(x)
                if sc:
                    scores.add(sc)
    s11 = _f(match_obj.get("s11", 0), 0)
    s22 = _f(match_obj.get("s22", 0), 0)
    return bool({"0-0", "1-1", "2-2", "3-3"} & scores) or (0 < s11 <= 7.2) or (0 < s22 <= 13.5)


def _money_flow_state(pred: Dict[str, Any]) -> Dict[str, Any]:
    mf = pred.get("money_flow", {}) if isinstance(pred.get("money_flow"), dict) else {}
    sharp = str(mf.get("sharp_money_direction", "unclear") or "unclear").lower()
    public = str(mf.get("public_money_direction", "unclear") or "unclear").lower()
    final_dir = str(pred.get("final_direction", ""))
    sharp_clear = sharp in VALID_DIRS
    public_clear = public in VALID_DIRS
    conflict = bool(sharp_clear and final_dir in VALID_DIRS and sharp != final_dir)
    reverse = bool(mf.get("reverse_line_movement"))
    return {"sharp": sharp, "public": public, "sharp_clear": sharp_clear, "public_clear": public_clear, "conflict": conflict, "reverse": reverse}


def _is_friendly_context(dna: Dict[str, Any], match_obj: Dict[str, Any]) -> bool:
    if dna.get("key") == "friendly_context":
        return True
    league = str(match_obj.get("league", "")).lower()
    return any(t in league for t in ["国际友谊", "国际赛", "友谊", "热身", "friendly"])


def _add_unique_tail_flags(pred: Dict[str, Any], *flags: str) -> None:
    cur = pred.get("tail_risk_flags", [])
    if not isinstance(cur, list):
        cur = [str(cur)] if cur else []
    cur.extend(str(f) for f in flags if str(f).strip())
    pred["tail_risk_flags"] = list(dict.fromkeys(cur))[:20]


def _apply_friendly_reading_prior_gate(
    pred: Dict[str, Any],
    match_obj: Dict[str, Any],
    audit: Dict[str, Any],
    web_used: bool,
    lineup_confirmed: bool,
    final_dir: str,
    draw_prob: float,
    draw_cluster: bool,
) -> None:
    """Friendlies: surface rotation/BTTS/draw-tail risk without changing score or direction."""
    dna = audit.get("league_dna", {}) if isinstance(audit.get("league_dna"), dict) else {}
    if not _is_friendly_context(dna, match_obj):
        return

    score = _score_from_candidate(pred.get("predicted_score"))
    candidates = pred.get("risk_score_candidates", [])
    if not isinstance(candidates, list):
        candidates = []
    candidates = _normalize_risk_score_candidates(candidates)

    btts_no = str(pred.get("btts", "")).strip().lower() in {"no", "n", "false", "否", "both_teams_no"}
    no_confirm = not (web_used and lineup_confirmed)
    clean_sheet_trap = final_dir in {"home", "away"} and score in {"1-0", "2-0", "0-1", "0-2"} and (no_confirm or btts_no or draw_cluster or draw_prob >= 23.0)
    if clean_sheet_trap:
        audit["rules_applied"].append("prematch_v2_friendly_clean_sheet_trap_guard")
        audit.setdefault("risk_hints", []).append({"max_tier": "C", "reason": "prematch_v2_friendly_clean_sheet_trap_guard", "tag": "friendly_clean_sheet_fragility"})
        _add_unique_tail_flags(pred, "friendly_clean_sheet_fragility", "friendly_btts_late_goal_risk", "friendly_2_2_draw_tail")
        if final_dir == "home":
            add_scores = ["1-1", "2-1", "2-2"]
        else:
            add_scores = ["1-1", "1-2", "2-2"]
        for sc in add_scores:
            _append_risk_candidate(candidates, sc, "friendly_context_tail", "友谊赛/热身赛零封路径脆弱，需保留BTTS与2-2平局尾部")

    rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    sp_home = _f(match_obj.get("sp_home"), 0)
    sp_away = _f(match_obj.get("sp_away"), 0)
    vote = match_obj.get("vote", {}) if isinstance(match_obj.get("vote"), dict) else {}
    public_home = _f(vote.get("win"), 0)
    public_away = _f(vote.get("lose"), 0)
    low_price_home = final_dir == "home" and 1.01 < sp_home <= 1.35 and public_home >= 65.0
    low_price_away = final_dir == "away" and 1.01 < sp_away <= 1.45 and public_away >= 65.0
    if tier in {"S", "A", "B", "C", "D"} and (low_price_home or low_price_away) and no_confirm:
        audit["rules_applied"].append("prematch_v2_friendly_favorite_overheat_cap")
        audit.setdefault("risk_hints", []).append({"max_tier": "C", "reason": "prematch_v2_friendly_favorite_overheat_cap", "tag": "friendly_favorite_overheat"})
        _add_unique_tail_flags(pred, "friendly_favorite_overheat", "friendly_draw_tail")
        for sc in (["1-1", "2-1", "2-2"] if final_dir == "home" else ["1-1", "1-2", "2-2"]):
            _append_risk_candidate(candidates, sc, "friendly_favorite_overheat", "友谊赛低赔/名气强队易成为公众入口，B级无首发确认不作精选")

    pred["risk_score_candidates"] = candidates[:12]


def extract_structured_prematch_factors(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort structured prematch factors from existing packet fields; no external calls."""
    intelligence = match_obj.get("intelligence", {}) if isinstance(match_obj.get("intelligence"), dict) else {}
    information = match_obj.get("information", {}) if isinstance(match_obj.get("information"), dict) else {}
    web = pred.get("web_research", {}) if isinstance(pred.get("web_research"), dict) else {}
    money = _money_flow_state(pred)
    text = _json_compact({
        "league": match_obj.get("league"),
        "intelligence": intelligence,
        "information": information,
        "expert_intro": match_obj.get("expert_intro"),
        "baseface": match_obj.get("baseface"),
        "contextual_logic": pred.get("contextual_logic"),
        "reason": pred.get("ai_native_reason", pred.get("reason", "")),
        "web_key_findings": web.get("key_findings") if isinstance(web, dict) else [],
    }, 10000).lower()

    def has_any(words: List[str]) -> bool:
        return any(str(w).lower() in text for w in words)

    h_inj = str(intelligence.get("h_inj", ""))
    a_inj = str(intelligence.get("g_inj", intelligence.get("away_inj", "")))
    injury_text = f"{h_inj} {a_inj}".lower()
    critical_words = ["门将", "中卫", "后腰", "队长", "头号", "核心", "射手"]
    critical_absence = any(w in injury_text for w in critical_words) or (any(w in injury_text for w in ["停赛", "受伤"]) and any(w in injury_text for w in ["主力", "核心", "队长", "头号"]))

    lineup_confirmed = has_any(["official_lineup", "confirmed_lineup", "lineup_confirmed", "首发已确认", "官方首发"])
    lineup_predicted = has_any(["预计首发", "预测首发", "probable lineup", "expected lineup"])
    lineup_unclear = not lineup_confirmed and not lineup_predicted

    rotation_risk = has_any(["轮换", "替补阵容", "二队", "青年队", "大幅轮休", "主力轮休", "rotation", "rotate", "rested"])
    fatigue_risk = has_any(["一周双赛", "连续客场", "短休", "加时", "刚踢完", "欧战后", "travel", "疲劳", "远征", "时差"])
    motivation_clear = has_any(["争冠", "保级", "争四", "欧战资格", "升级", "晋级", "决赛", "半决赛", "必须", "主场告别", "战意明确", "motivation"])
    motivation_unclear = has_any(["无欲无求", "锁定", "提前", "战意不足", "排名已定"]) or not motivation_clear
    weather_risk = has_any(["大雨", "暴雨", "大风", "雪", "高温", "低温", "人工草", "草皮", "湿滑", "weather", "pitch"])
    referee_risk = has_any(["红牌", "黄牌", "点球", "裁判", "严哨", "referee", "penalty"])
    market_confirmed = bool(money.get("sharp_clear")) or has_any(["升盘", "降水", "盘口支持", "资金支持", "sharp", "steam"])
    market_conflict = bool(money.get("conflict") or money.get("reverse")) or has_any(["资金分歧", "盘口反向", "反向资金", "退盘", "热门不升盘", "热度过高但不升盘"])
    web_sources = web.get("sources", []) if isinstance(web, dict) else []
    web_source_count = len(web_sources) if isinstance(web_sources, list) else 0

    score = 100
    penalties = []
    if lineup_unclear:
        score -= 22; penalties.append("lineup_unclear")
    if rotation_risk:
        score -= 16; penalties.append("rotation_risk")
    if fatigue_risk:
        score -= 10; penalties.append("fatigue_or_travel")
    if critical_absence:
        score -= 12; penalties.append("critical_absence")
    if motivation_unclear:
        score -= 10; penalties.append("motivation_unclear")
    if market_conflict:
        score -= 22; penalties.append("market_conflict")
    elif not market_confirmed:
        score -= 12; penalties.append("market_unconfirmed")
    if web_source_count <= 0:
        score -= 14; penalties.append("no_web_sources")
    if weather_risk:
        score -= 6; penalties.append("weather_pitch_risk")
    if referee_risk:
        score -= 4; penalties.append("referee_risk")

    return {
        "version": "prematch_structured_v1",
        "lineup_confirmed": lineup_confirmed,
        "lineup_predicted": lineup_predicted,
        "lineup_unclear": lineup_unclear,
        "rotation_risk": rotation_risk,
        "fatigue_risk": fatigue_risk,
        "motivation_clear": motivation_clear,
        "motivation_unclear": motivation_unclear,
        "critical_absence": critical_absence,
        "weather_risk": weather_risk,
        "referee_risk": referee_risk,
        "market_confirmed": market_confirmed,
        "market_conflict": market_conflict,
        "web_source_count": web_source_count,
        "structured_quality_score": max(0, min(100, score)),
        "penalties": penalties,
        "injury_summary": {"home": h_inj[:300], "away": a_inj[:300]},
    }


def _structured_confirmation_bonus(factors: Dict[str, Any], final_dir: str) -> int:
    bonus = 0
    if factors.get("lineup_confirmed"):
        bonus += 18
    if factors.get("market_confirmed"):
        bonus += 16
    if factors.get("motivation_clear"):
        bonus += 10
    if factors.get("web_source_count", 0) >= 2:
        bonus += 8
    if final_dir == "away" and not factors.get("market_confirmed"):
        bonus -= 20
    return bonus


def _context_text_for_gate(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> str:
    return _json_compact({
        "league": match_obj.get("league"),
        "match_num": match_obj.get("match_num"),
        "intelligence": match_obj.get("intelligence"),
        "information": match_obj.get("information"),
        "expert_intro": match_obj.get("expert_intro"),
        "baseface": match_obj.get("baseface"),
        "contextual_logic": pred.get("contextual_logic"),
        "reason": pred.get("ai_native_reason", pred.get("reason", "")),
    }, 6000).lower()


def _match_context_flags(pred: Dict[str, Any], match_obj: Dict[str, Any], dna: Dict[str, Any]) -> Dict[str, Any]:
    league = str(match_obj.get("league", ""))
    text = _context_text_for_gate(pred, match_obj)
    cup_like = dna.get("key") == "cup_or_cross_context" or any(x in league for x in ["杯", "亚冠", "欧冠", "欧联", "世俱杯", "Cup"])
    cross_region = any(x in league for x in ["亚冠", "世俱杯", "解放者", "南球杯"]) or any(t in text for t in ["跨洲", "中立场", "neutral", "远征", "长途", "旅行", "时差"])
    rotation_risk = any(t in text for t in ["轮休", "轮换", "替补", "二队", "青年", "休息", "rotation", "rotate", "rested"])
    importance_unclear = cup_like and not any(t in text for t in ["争冠", "保级", "必须", "晋级", "决赛", "半决赛", "主场告别", "战意", "motivation"])
    is_worldcup = "世界杯" in league or "world cup" in league.lower() or "worldcup" in league.lower()
    worldcup_group_r3 = is_worldcup and any(t in text for t in ["小组赛第三轮", "小组赛第3轮", "小组赛末轮", "group r3", "group stage r3"])
    worldcup_knockout = is_worldcup and (not worldcup_group_r3 or any(t in text for t in ["淘汰赛", "1/8", "八分之一", "1/16", "十六分之一", "1/4", "四分之一", "半决赛", "决赛", "16强", "32强", "8强", "四强", "加时", "点球"]))
    worldcup_r3 = worldcup_group_r3 and not worldcup_knockout
    already_qualified_or_can_accept_less = worldcup_r3 and any(t in text for t in ["已出线", "提前晋级", "锁定出线", "打平即可", "小负即可", "轮换", "轮休", "保留主力", "避强签", "头名", "第二名"])
    must_win_or_need_margin = worldcup_r3 and any(t in text for t in ["必须取胜", "唯有取胜", "至少赢", "净胜球", "抢头名", "争最佳第三", "背水一战", "生死战", "抢分", "晋级希望"])
    name_favorite = False
    sp_h = _f(match_obj.get("sp_home"), 0)
    sp_a = _f(match_obj.get("sp_away"), 0)
    if sp_h > 1.01 and sp_a > 1.01:
        name_favorite = min(sp_h, sp_a) <= 1.75
    return {
        "cup_like": cup_like,
        "cross_region": cross_region,
        "rotation_risk": rotation_risk,
        "importance_unclear": importance_unclear,
        "worldcup_r3": worldcup_r3,
        "worldcup_knockout": worldcup_knockout,
        "already_qualified_or_can_accept_less": already_qualified_or_can_accept_less,
        "must_win_or_need_margin": must_win_or_need_margin,
        "name_favorite": name_favorite,
    }


def _weak_home_win_context(pred: Dict[str, Any], match_obj: Dict[str, Any], draw_prob: float, edge_gap: float, draw_cluster: bool) -> bool:
    if pred.get("final_direction") != "home":
        return False

    # [vMAX 重构]: 大球对攻模态或高海拔等非结构化特质，豁免弱主胜防平锁
    dna = _league_dna_profile(str(match_obj.get("league", "")).lower())
    expected_goals = _f(pred.get("expected_total_goals", 0))
    if expected_goals >= 2.8 or dna.get("goal_mode") == "high":
        return False

    score = _score_from_candidate(pred.get("predicted_score"))
    total = _score_total(score)
    home_pct = _f(pred.get("home_win_pct"), 0)
    sp_h = _f(match_obj.get("sp_home"), 0)
    return bool(
        (home_pct and home_pct <= 47.0)
        or edge_gap <= 9.0
        or (draw_prob >= 27.0 and draw_cluster)
        or score in {"1-0", "2-1"}
        or (total is not None and total <= 2 and 1.70 <= sp_h <= 2.35)
    )


def assign_selection_layer(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """Assign user-facing selection layer after gates; never changes score/direction."""
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    audit = pred.get("pre_match_factor_audit", {}) if isinstance(pred.get("pre_match_factor_audit"), dict) else {}
    rules = set(str(x) for x in audit.get("rules_applied", []) if str(x))
    tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    final_dir = str(pred.get("final_direction", ""))
    conf = int(_clip(_f(rec.get("bet_confidence", pred.get("confidence", 0)), 0), 0, 100))
    draw_prob = _f(audit.get("draw_probability_watch", pred.get("draw_pct", 0)), 0)
    edge_gap = _f(audit.get("edge_gap", 0), 0)
    dq = _f(audit.get("data_quality_score", 0), 0)
    high_tail = _f(audit.get("high_goal_tail_pct", 0), 0)
    structured_factors = audit.get("structured_factors", {}) if isinstance(audit.get("structured_factors"), dict) else {}
    confirmation_bonus = _structured_confirmation_bonus(structured_factors, final_dir)
    gate_pass = bool(pred.get("recommend_gate_pass"))

    hard_no_bet_rules = {
        "prematch_v2_money_flow_conflict_no_bet",
        "prematch_v2_strong_draw_cluster_no_bet",
        "prematch_v2_structured_market_conflict_no_bet",
    }
    away_unconfirmed = "prematch_v2_away_win_without_external_market_confirmation" in rules
    cup_context = any(r in rules for r in [
        "prematch_v2_cup_cross_context_lineup_motivation_required",
        "prematch_v2_cross_region_requires_external_confirmation",
    ])
    weak_home_draw = "prematch_v2_weak_home_win_draw_guard" in rules
    draw_defense = "prematch_v2_draw_defense_gate" in rules or "prematch_v2_high_draw_league_non_draw_cap" in rules
    high_vol = "prematch_v2_high_volatility_league_requires_confirmation" in rules
    friendly_clean_sheet = "prematch_v2_friendly_clean_sheet_trap_guard" in rules
    friendly_overheat = "prematch_v2_friendly_favorite_overheat_cap" in rules

    layer = "观察"
    stake = 0.0
    hedge = []
    reasons = []

    if hard_no_bet_rules & rules:
        layer, stake = "放弃", 0.0
        reasons.append("硬闸门触发")
    elif pred.get("recommendation_tier") == "D" and final_dir == "away" and confirmation_bonus >= 24 and away_unconfirmed and not (cup_context or high_vol):
        layer, stake = "观察", 0.0
        hedge.append("临场确认后客不败")
        reasons.append("客胜缺确认被硬降D，但结构化信息有一定支持，保留观察")
    elif pred.get("recommendation_tier") == "D":
        layer, stake = "放弃", 0.0
        reasons.append("等级为D")
    elif gate_pass and tier in {"S", "A"} and (conf + confirmation_bonus) >= 72 and dq >= 55 and not rules:
        league_str = str(match_obj.get("league", "")).lower()
        is_nordic_hot = league_str in {"挪超", "瑞典超", "瑞超"} and _f(pred.get("home_win_pct"), 0) > 65.0

        if is_nordic_hot:
            layer, stake = "防平", 0.25
            reasons.append("北欧赛事主胜大热(>65%)，强制降级为防平观察")
            hedge.append("防冷")
        else:
            layer, stake = "主推", 1.0
            reasons.append("推荐闸门通过且结构化因子确认充分")
    elif friendly_clean_sheet or friendly_overheat:
        layer, stake = "防平", 0.25
        hedge.extend(["平局", "2-2尾部"] if friendly_clean_sheet else ["平局", "强队热度降温"])
        reasons.append("友谊赛/热身赛先验触发：低赔或零封路径只作防平观察")
    elif gate_pass and tier in {"A", "B"} and (conf + confirmation_bonus) >= 64 and not (away_unconfirmed or cup_context or weak_home_draw):
        layer, stake = "小注", 0.5
        reasons.append("推荐闸门通过但存在轻中度风险")
    elif (not gate_pass) and tier == "C" and final_dir == "away" and confirmation_bonus >= 22 and not (cup_context or hard_no_bet_rules & rules):
        layer, stake = "小注", 0.25
        hedge.append("客不败/临场水位确认")
        reasons.append("客胜原被降级，但结构化首发/市场/web确认足够，恢复为小注观察")
    elif (not gate_pass) and tier == "D" and final_dir == "away" and confirmation_bonus >= 24 and away_unconfirmed and not (cup_context or hard_no_bet_rules & rules or high_vol):
        layer, stake = "观察", 0.0
        hedge.append("临场确认后客不败")
        reasons.append("客胜缺确认被硬降D，但结构化信息有一定支持，保留观察")
    elif weak_home_draw or (draw_defense and final_dir != "draw"):
        layer, stake = "防平", 0.25
        hedge.append("平局")
        if draw_prob >= 29 or edge_gap <= 8:
            hedge.append("双选/不败优先")
        reasons.append("平局防线触发，胜负方向只能防平观察")
    elif away_unconfirmed and final_dir == "away":
        layer, stake = "观察", 0.0
        hedge.append("临场确认后小注客队/客不败")
        reasons.append("客胜缺少外部市场或sharp确认")
    elif cup_context:
        layer, stake = "观察", 0.0
        hedge.append("等待官方首发/战意/临场盘口")
        reasons.append("杯赛或跨洲场景需要临场确认")
    elif high_vol or high_tail >= 45:
        layer, stake = "观察", 0.0
        hedge.append("比分簇替代单点")
        reasons.append("高波动/高比分尾部，不适合单点重注")
    elif tier == "C":
        layer, stake = "观察", 0.0
        reasons.append("C级仅观察，不进入投注池")
    else:
        layer, stake = "观察", 0.0
        reasons.append("默认观察")

    if layer == "放弃":
        stake = 0.0
    pred["selection_layer"] = layer
    pred["selection_stake_unit"] = stake
    pred["selection_hedge_suggestions"] = list(dict.fromkeys(hedge))[:6]
    pred["selection_layer_reasons"] = list(dict.fromkeys(reasons))[:8]
    pred["selection_confirmation_bonus"] = confirmation_bonus
    # Backward-compatible Chinese summary for frontends that prefer one field.
    pred["final_action"] = layer
    return pred


def apply_pre_match_factor_v2_gate(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """综合赛前因子风控闸门：只降推荐/补风险标签，不改比分和方向。"""
    engine = prediction_engine()
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    rec = pred.setdefault("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    if not isinstance(pred.get("recommendation"), dict):
        pred["recommendation"] = rec

    league = str(match_obj.get("league", ""))
    dna = _league_dna_profile(league)
    context_flags = _match_context_flags(pred, match_obj, dna)
    structured_factors = extract_structured_prematch_factors(pred, match_obj)
    web_used, lineup_confirmed = _has_confirmed_web_or_lineup(pred, match_obj)
    lineup_confirmed = bool(lineup_confirmed or structured_factors.get("lineup_confirmed"))
    mf = _money_flow_state(pred)
    probs = _extract_prob_map_0_100(pred.get("direction_probs")) or {
        "home": _f(pred.get("home_win_pct"), 0), "draw": _f(pred.get("draw_pct"), 0), "away": _f(pred.get("away_win_pct"), 0)
    }
    final_dir = str(pred.get("final_direction", ""))
    final_prob = _f(probs.get(final_dir), 0)
    # v20.7 P0 去污: 方向概率不再与泊松 matrix_direction_probs 做 max 融合,仅用 AI 读盘。
    draw_prob = _f(probs.get("draw"), 0)
    away_prob = _f(probs.get("away"), 0)
    home_prob = _f(probs.get("home"), 0)
    sorted_probs = sorted([_f(v, 0) for k, v in probs.items() if k in VALID_DIRS], reverse=True)
    edge_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) >= 2 else 0
    # v20.7 P0 去污: high_tail 原取自泊松 matrix_goal_probs,现泊松已删除。
    # 保持行为等价: matrix 缺失 → high_tail 退化为 0(该泊松高进球尾部信号不再参与),不引入新数据源。
    high_tail = 0.0
    draw_cluster = _draw_cluster_present(pred, match_obj)

    data_quality_score = 100
    if not web_used:
        data_quality_score -= 28
    if not lineup_confirmed:
        data_quality_score -= 22
    if not mf["sharp_clear"]:
        data_quality_score -= 18
    if not match_obj.get("change"):
        data_quality_score -= 8
    structured_score = _f(structured_factors.get("structured_quality_score"), data_quality_score)
    data_quality_score = round((max(0, min(100, data_quality_score)) * 0.55) + (structured_score * 0.45), 1)

    audit = {
        "version": PREMATCH_V2_VERSION,
        "league_dna": dna,
        "match_context_flags": context_flags,
        "structured_factors": structured_factors,
        "web_used_with_sources": web_used,
        "lineup_confirmed": lineup_confirmed,
        "money_flow": mf,
        "data_quality_score": data_quality_score,
        "edge_gap": round(edge_gap, 2),
        "draw_probability_watch": round(draw_prob, 2),
        "draw_cluster_present": draw_cluster,
        "high_goal_tail_pct": round(high_tail, 2),
        "rules_applied": [],
    }

    def apply(max_tier: str, reason: str, tag: str) -> None:
        audit["rules_applied"].append(reason)
        audit.setdefault("risk_hints", []).append({"max_tier": max_tier, "reason": reason, "tag": tag})
        # v20.6: prematch 本地层只记录 risk hints，避免成为第四个足球裁判。
        # 硬降级交给 AI 终审 prompt 的 bet_action / recommendation，或前端展示 final_action 风险。

    # 友谊赛/热身赛读盘先验：只补风险与审计，不改 AI 终审方向/比分。
    _apply_friendly_reading_prior_gate(pred, match_obj, audit, web_used, lineup_confirmed, final_dir, draw_prob, draw_cluster)

    # P0 结构化因子硬风险：轮换/战意/关键伤停/市场冲突必须进入推荐层。
    if structured_factors.get("market_conflict"):
        apply("D", "prematch_v2_structured_market_conflict_no_bet", "prematch_v2_structured_market_conflict")
    if structured_factors.get("critical_absence") and not lineup_confirmed:
        apply("C", "prematch_v2_critical_absence_without_lineup_confirmation", "prematch_v2_critical_absence")
    if structured_factors.get("rotation_risk") and not lineup_confirmed:
        apply("C", "prematch_v2_rotation_risk_requires_lineup", "prematch_v2_rotation_risk")
    if structured_factors.get("fatigue_risk") and final_dir == "away":
        apply("C", "prematch_v2_away_fatigue_travel_risk", "prematch_v2_away_fatigue")

    # P0 世界杯淘汰赛：小组赛已结束，热门穿盘/大胜必须确认90分钟语义、加时风险和盘口支持。
    if engine.AI_RUN_MODE not in {"single_pass", "panel"} and context_flags.get("worldcup_knockout"):
        _ko_score = _score_from_candidate(pred.get("predicted_score"))
        _ko_h, _ko_a = _parse_score(_ko_score)
        _ko_margin = abs(_ko_h - _ko_a) if (_ko_h is not None and _ko_a is not None) else 0
        if final_dir in {"home", "away"} and _ko_margin >= 2 and (not web_used or data_quality_score < 55):
            apply("B", "prematch_v2_worldcup_ko_blowout_requires_confirmation", "prematch_v2_worldcup_ko_blowout_confirmation")
        if final_dir != "draw" and draw_cluster and (not web_used or data_quality_score < 55):
            apply("B", "prematch_v2_worldcup_ko_extra_time_draw_risk", "prematch_v2_worldcup_ko_draw_extra_time")

    # P0 世界杯第三轮：仅在明确小组赛R3时启用；已出线/可接受平或小负/轮换方，不允许被包装成热门强推。
    if engine.AI_RUN_MODE not in {"single_pass", "panel"} and context_flags.get("worldcup_r3"):
        if context_flags.get("already_qualified_or_can_accept_less") and context_flags.get("rotation_risk") and final_dir != "draw":
            apply("C", "prematch_v2_worldcup_r3_rotation_or_qualification_cap", "prematch_v2_worldcup_r3_rotation")
        if context_flags.get("already_qualified_or_can_accept_less") and final_dir != "draw" and draw_cluster:
            apply("C", "prematch_v2_worldcup_r3_draw_or_small_loss_trap", "prematch_v2_worldcup_r3_draw_trap")
        if context_flags.get("must_win_or_need_margin") and not web_used:
            apply("C", "prematch_v2_worldcup_r3_motivation_without_external_confirmation", "prematch_v2_worldcup_r3_unverified_motivation")
        # [R3热门保平先验·实证20260626] 自对账: 强弱悬殊却踢平是R3/后期轮高频系统偏差
        # (西班牙0-0/葡萄牙1-1/卡塔尔1-1/沙特1-1/厄瓜多尔0-0)。根因=已出线大轮换+控分慢热。
        # 即使AI未显式写"已出线/轮换"，只要 R3+名气热门+判净胜>=2 的穿盘大胜，无联网证据证明仍派主力刷净胜球时，
        # 强制把热门大胜降为最高 B(不进主推)，并标记防平。专治高信心强队被逼平翻车。
        _r3_score = _score_from_candidate(pred.get("predicted_score"))
        _r3_h, _r3_a = _parse_score(_r3_score)
        _r3_margin = abs(_r3_h - _r3_a) if (_r3_h is not None and _r3_a is not None) else 0
        if (context_flags.get("name_favorite") and final_dir in {"home", "away"} and _r3_margin >= 2
                and not (context_flags.get("must_win_or_need_margin") and web_used)):
            apply("B", "prematch_v2_worldcup_r3_favorite_blowout_hold_prior_caps_to_B", "prematch_v2_worldcup_r3_favorite_hold")
            if not web_used or context_flags.get("already_qualified_or_can_accept_less") or context_flags.get("rotation_risk"):
                apply("C", "prematch_v2_worldcup_r3_favorite_blowout_unverified_draw_defense", "prematch_v2_worldcup_r3_favorite_hold_draw")

    # P0 数据质量：无外部来源/无首发时，不能把上下文判断包装成高置信精选。
    data_quality_hard_context = final_dir == "away" or (final_dir != "draw" and bool(draw_cluster)) or dna.get("volatility") == "high" or high_tail >= 45.0
    if data_quality_score < 35 and data_quality_hard_context and str(rec.get("tier", "D")).upper() in {"S", "A"}:
        apply("B", "prematch_v2_data_quality_below_35_no_high_grade", "prematch_v2_low_data_quality")
    elif data_quality_score < 55 and str(rec.get("tier", "D")).upper() in {"S", "A"} and data_quality_hard_context:
        apply("B", "prematch_v2_data_quality_below_55_caps_to_B", "prematch_v2_medium_data_quality")
    elif (not web_used or not lineup_confirmed) and str(rec.get("tier", "D")).upper() in {"S", "A"} and data_quality_hard_context:
        apply("B", "prematch_v2_missing_web_or_lineup_caps_to_B", "prematch_v2_missing_web_or_lineup")

    # P0 平局防线：弱优势/平赔簇/矩阵平局高时，胜负方向不进强推。
    if final_dir != "draw" and (draw_prob >= 31.0 or (draw_cluster and edge_gap <= 10.0) or edge_gap <= 6.0):
        apply("C", "prematch_v2_draw_defense_gate", "prematch_v2_draw_defense")
        if draw_prob >= 34.0 or (draw_cluster and edge_gap <= 5.0):
            apply("D", "prematch_v2_strong_draw_cluster_no_bet", "prematch_v2_strong_draw_cluster")

    # P0 弱主胜防平：主胜小比分/弱边际/高平局联赛，不能直接进主推。
    if _weak_home_win_context(pred, match_obj, draw_prob, edge_gap, draw_cluster):
        league_str = str(match_obj.get("league", "")).lower()
        is_mls_or_nordic = league_str in {"美职", "mls", "美职联", "挪超", "瑞超", "瑞典超", "芬超"}
        # [vMAX重构]: 对波动高但分胜负概率高(BTTS大)的联赛，免除硬性的"C"级锁
        if (dna.get("draw_risk") == "high" or draw_prob >= 30.0 or not web_used) and not is_mls_or_nordic:
            apply("C", "prematch_v2_weak_home_win_draw_guard", "prematch_v2_weak_home_win_draw_guard")
        else:
            apply("B", "prematch_v2_weak_home_win_needs_confirmation", "prematch_v2_weak_home_win")

    # P0 杯赛/跨洲/名气强队：未确认首发和战意时，不追名气强队。
    if context_flags.get("cup_like") or context_flags.get("cross_region"):
        if context_flags.get("rotation_risk") or context_flags.get("importance_unclear") or not lineup_confirmed:
            if context_flags.get("name_favorite") or final_dir in {"home", "away"}:
                apply("C", "prematch_v2_cup_cross_context_lineup_motivation_required", "prematch_v2_cup_cross_context")
        if context_flags.get("cross_region") and not web_used:
            apply("C", "prematch_v2_cross_region_requires_external_confirmation", "prematch_v2_cross_region")

    # P0 客胜二次审核：无sharp/无web/高波动联赛下的客胜不作主推。
    if final_dir == "away":
        if dna.get("away_penalty", 0) >= 2 or (not web_used and not mf["sharp_clear"]):
            apply("D", "prematch_v2_away_win_without_external_market_confirmation", "prematch_v2_away_win_second_review")
        elif dna.get("away_penalty", 0) >= 1 or final_prob <= 46 or away_prob <= home_prob + 6:
            apply("C", "prematch_v2_away_win_context_risk", "prematch_v2_away_win_context_risk")

    # 联赛DNA：德甲/美职/北欧等高波动，尤其末段/无web时降级。
    if dna.get("volatility") == "high" and (not web_used or high_tail >= 34.0):
        if final_dir == "away":
            apply("C", "prematch_v2_high_volatility_league_requires_confirmation", "prematch_v2_high_volatility_league")
        else:
            apply("B", "prematch_v2_high_volatility_league_requires_confirmation", "prematch_v2_high_volatility_league")
    if dna.get("draw_risk") == "high" and final_dir != "draw" and draw_prob >= 27.0:
        apply("C", "prematch_v2_high_draw_league_non_draw_cap", "prematch_v2_high_draw_league")

    # 资金流：sharp反向/反向盘口未解释，直接放弃；sharp不明则限制高等级。
    if mf["conflict"] or mf["reverse"]:
        apply("D", "prematch_v2_money_flow_conflict_no_bet", "prematch_v2_money_flow_conflict")
    elif not mf["sharp_clear"] and str(rec.get("tier", "D")).upper() in {"S", "A"}:
        apply("B", "prematch_v2_sharp_unclear_no_A_or_S", "prematch_v2_sharp_unclear")

    # high_btts_tail / 高比分尾部：不是自动反向，但会压低单点胜负信心。
    if high_tail >= 45.0 and final_dir != "draw":
        if final_dir == "away" or edge_gap <= 8.0:
            apply("C", "prematch_v2_high_goal_tail_direction_instability", "prematch_v2_high_goal_tail")
        else:
            apply("B", "prematch_v2_high_goal_tail_direction_instability", "prematch_v2_high_goal_tail")

    pred["pre_match_factor_audit"] = audit
    pred.setdefault("validation_warnings", []).extend([f"prematch_v2:{r}" for r in audit["rules_applied"]])
    pred["validation_warnings"] = list(dict.fromkeys(str(x) for x in pred.get("validation_warnings", []) if str(x).strip()))[:80]
    pred["recommendation_downgrade_reasons"] = list(dict.fromkeys(str(x) for x in pred.get("recommendation_downgrade_reasons", []) if str(x).strip()))[:80]
    pred["recommend_gate_reasons"] = list(dict.fromkeys(str(x) for x in pred.get("recommend_gate_reasons", []) if str(x).strip()))[:80]

    rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    tier = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
    pred["recommendation_tier"] = tier
    pred["recommend_gate_pass"] = bool(rec.get("is_recommended", False)) and _min_tier_ok(tier)
    pred["direction_tier"] = tier
    pred["score_tier"] = tier
    if audit["rules_applied"] and not pred.get("recommend_gate_pass"):
        pred.setdefault("recommend_gate_reasons", []).append("prematch_v2_risk_hints_present")
    return pred
