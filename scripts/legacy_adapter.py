"""Compatibility for archived non-panel output formats and historical score shapers."""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

if __package__:
    from .ai_response import (
        _protocol_enforce_prediction,
    )
    from .evidence_builder import (
        _derived_tail_scores_all, derive_mid_tail_risk, derive_ou_head, derive_tail_risk,
        get_market_odds_for_score,
    )
    from .gates import (
        _collect_score_candidates_for_gate, _max_direction_probability, _raw_btts_yes_signal,
        detect_non_minnow_upset_corridor,
    )
    from .prediction_utils import (
        VALID_DIRS, _clip, _dir_from_any, _direction_cn, _f, _json_compact, _min_tier_ok, _parse_score,
        _prob_to_float, _score_btts, _score_direction, _score_display_label, _score_from_candidate,
        _score_goal_band, _score_total, prediction_engine,
    )
else:
    from ai_response import (
        _protocol_enforce_prediction,
    )
    from evidence_builder import (
        _derived_tail_scores_all, derive_mid_tail_risk, derive_ou_head, derive_tail_risk,
        get_market_odds_for_score,
    )
    from gates import (
        _collect_score_candidates_for_gate, _max_direction_probability, _raw_btts_yes_signal,
        detect_non_minnow_upset_corridor,
    )
    from prediction_utils import (
        VALID_DIRS, _clip, _dir_from_any, _direction_cn, _f, _json_compact, _min_tier_ok, _parse_score,
        _prob_to_float, _score_btts, _score_direction, _score_display_label, _score_from_candidate,
        _score_goal_band, _score_total, prediction_engine,
    )


def _apply_lopsided_consolation_goal_gate(pred: Dict[str, Any]) -> Dict[str, Any]:
    """Fix1 (确定性后处理): 强弱悬殊、高信心胜场，压掉负方的单个安慰球。

    仅在同时满足时生效(保守，避免 n=4 过拟合)：
      - final_direction 为 home/away 胜
      - 胜方信心 ≥ 70 (强热)
      - 负方进球 == 1 且胜方进球 ≥ 3 (净胜 ≥2 的“安慰球”形态)
    动作：负方 1→0 (4-1→4-0, 3-1→3-0)，保持 final_direction 不变，
    同步 goal_band/btts/top3[0]，并在 validation_warnings 记录溯源。
    不修改推荐等级(只改比分形态，不动闸门)。
    """
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    final_dir = str(pred.get("final_direction", ""))
    if final_dir not in ("home", "away"):
        return pred
    score = _score_from_candidate(pred.get("predicted_score"))
    h, a = _parse_score(score)
    if h is None or a is None:
        return pred
    winner, loser = (h, a) if final_dir == "home" else (a, h)
    if not (loser == 1 and winner >= 3):
        return pred
    _, conf = _max_direction_probability(pred)
    if conf < 70.0:
        return pred
    new_h, new_a = (h, a - 1) if final_dir == "home" else (h - 1, a)
    new_score = f"{new_h}-{new_a}"
    if _score_direction(new_score) != final_dir:
        return pred  # 安全网：绝不能改变方向
    old_score = score
    pred["predicted_score"] = new_score
    try:
        pred["goal_band"] = _score_goal_band(new_score)
        pred["btts"] = _score_btts(new_score)
    except Exception:
        pass
    top3 = pred.get("top3")
    if isinstance(top3, list) and top3 and isinstance(top3[0], dict):
        if _score_from_candidate(top3[0].get("score")) == old_score:
            top3[0]["score"] = new_score
            top3[0].setdefault("logic", "")
            top3[0]["logic"] = (str(top3[0]["logic"]) + " |audit_consolation_goal_compressed").strip()
    warnings = pred.setdefault("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = [str(warnings)] if warnings else []
        pred["validation_warnings"] = warnings
    warnings.append(f"lopsided_consolation_goal_compressed:{old_score}->{new_score}")
    pred["validation_warnings"] = list(dict.fromkeys(warnings))
    pred["score_shape_calibrated"] = True
    return pred


def _score_shape_selector(pred: Dict[str, Any], match_obj: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Re-rank score candidates without changing the final direction.

    This is the missing score-shape layer between AI single-score output and
    recommendation gates. It consumes the existing AI/market candidates and
    only promotes scores that preserve final_direction.
    """
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    final_dir = _dir_from_any(pred.get("final_direction"))
    score = _score_from_candidate(pred.get("predicted_score"))
    h, a = _parse_score(score)
    if final_dir not in VALID_DIRS or h is None or a is None:
        return pred

    raw_item = pred.get("raw_item", {}) if isinstance(pred.get("raw_item"), dict) else {}
    candidates = _collect_score_candidates_for_gate(pred, raw_item)
    candidate_scores = []
    for c in candidates:
        sc = _score_from_candidate(c.get("score"))
        if _parse_score(sc)[0] is not None and sc not in candidate_scores:
            candidate_scores.append(sc)
    if score not in candidate_scores:
        candidate_scores.insert(0, score)

    goal_band = str(pred.get("goal_band", "")).strip().lower()
    btts_yes = _raw_btts_yes_signal(pred, raw_item) or str(pred.get("btts", "")).strip().lower() in {"yes", "y", "true", "是"}
    compact = _json_compact({
        "tail_risk_flags": pred.get("tail_risk_flags") or raw_item.get("tail_risk_flags"),
        "score_cluster_audit": pred.get("score_cluster_audit") or raw_item.get("score_cluster_audit"),
        "goal_market_audit": pred.get("goal_market_audit") or raw_item.get("goal_market_audit"),
    }, 2500).lower()
    high_goal_tail = goal_band in {"4+", "high", "4"} or any(t in compact for t in ["4+", "high_btts", "高比分", "tail", "尾部"])
    low_goal_signal = goal_band in {"0-1", "0", "1", "low"} or any(t in compact for t in ["0-0", "low", "闷局", "低比分"])

    promoted = ""
    reason = ""

    # 1) Clean-sheet over-anchor: promote same-direction BTTS candidate when
    # the AI/market evidence already surfaced BTTS or fight-back tails.
    if final_dir == "home" and a == 0 and btts_yes:
        for sc in [f"{h}-{1}", f"{max(h + 1, 2)}-1"]:
            if _score_direction(sc) == final_dir and sc in candidate_scores:
                promoted, reason = sc, "score_shape_selector_btts_clean_sheet_uplift"
                break
    elif final_dir == "away" and h == 0 and btts_yes:
        for sc in [f"1-{a}", f"1-{max(a + 1, 2)}"]:
            if _score_direction(sc) == final_dir and sc in candidate_scores:
                promoted, reason = sc, "score_shape_selector_btts_clean_sheet_uplift"
                break

    # 2) Draw band selector: keep draw direction but allow low/high draw bands
    # when existing evidence explicitly points away from the 1-1 default.
    if not promoted and final_dir == "draw":
        draw_order = [score]
        if high_goal_tail:
            draw_order = ["2-2", "3-3", score, "1-1", "0-0"]
        elif low_goal_signal:
            draw_order = ["0-0", score, "1-1", "2-2"]
        for sc in draw_order:
            if _score_direction(sc) == "draw" and (sc == score or sc in candidate_scores):
                promoted = sc
                if promoted != score:
                    reason = "score_shape_selector_draw_band_rerank"
                break

    if promoted and promoted != score and _score_direction(promoted) == final_dir:
        old_score = score
        pred["predicted_score"] = promoted
        pred["goal_band"] = _score_goal_band(promoted)
        pred["btts"] = _score_btts(promoted)
        pred["score_shape_calibrated"] = True
        pred.setdefault("score_shape_selector", {})
        pred["score_shape_selector"].update({"old_score": old_score, "new_score": promoted, "reason": reason})
        pred.setdefault("validation_warnings", []).append(f"{reason}:{old_score}->{promoted}")

    # Preserve a candidate distribution for consumers; do not force the old
    # predicted_score into rank #1.
    dist = []
    seen = set()
    for sc in [pred.get("predicted_score"), *candidate_scores]:
        sc = _score_from_candidate(sc)
        if _parse_score(sc)[0] is None or sc in seen:
            continue
        if _score_direction(sc) != final_dir:
            continue
        seen.add(sc)
        probability = next((c["prob"] for c in candidates
                            if c.get("score") == sc and c.get("source") in
                            {"top3", "top_score_candidates", "raw_top3"}), 0.0)
        dist.append({"score": sc, "prob": probability, "logic": "score_shape_selector_candidate"})
        if len(dist) >= 5:
            break
    if dist:
        pred["score_distribution"] = dist
        pred["score_shape_candidates"] = dist
        if not pred.get("top3"):
            pred["top3"] = dist[:3]
    pred["validation_warnings"] = list(dict.fromkeys(pred.get("validation_warnings", [])))
    return pred


def _direction_pct_display(pct: Dict[str, Any]) -> Dict[str, float]:
    return {k: round(_f(pct.get(k), 0.0), 1) for k in ["home", "draw", "away"]}


def _goal_range_from_score(score: str) -> Tuple[int, int, str]:
    total = _score_total(score)
    if total is None:
        return 0, 0, "ai_native_unknown"
    if total <= 1:
        return 0, 1, "ai_native_0_1_goals"
    if total == 2:
        return 1, 2, "ai_native_2_goals"
    if total == 3:
        return 2, 3, "ai_native_3_goals"
    if total == 4:
        return 3, 4, "ai_native_4_goals"
    if total == 5:
        return 4, 5, "ai_native_5_goals"
    return 5, 8, "ai_native_6plus_goals"


def _legacy_model_score(ai_r: Dict[str, Any], model_name: str, final_score: str) -> str:
    phase1 = ai_r.get("phase1_model_outputs", {}) if isinstance(ai_r.get("phase1_model_outputs"), dict) else {}
    row = phase1.get(model_name, {}) if isinstance(phase1.get(model_name), dict) else {}
    sc = _score_from_candidate(row.get("predicted_score", "")) if row else ""
    if _parse_score(sc)[0] is not None:
        return sc
    return ""


def _compute_model_consensus(ai_r: Dict[str, Any], final_direction: str) -> Tuple[Optional[int], int]:
    """按 phase1 各模型方向与终审方向的一致数计算共识 (2026-07-02 内容修).

    背景: model_consensus 字段此前硬编码 None, 前端"X/N模型一致"展示失效。
    规则: 只统计实际在场(有phase1输出)的模型 —— GPT http_524 缺席时按在场
    模型算, 不虚增分母。方向优先取模型自报 final_direction, 缺失时由
    predicted_score 推导。无在场模型返回 (None, 0)。
    """
    phase1 = ai_r.get("phase1_model_outputs", {}) if isinstance(ai_r.get("phase1_model_outputs"), dict) else {}
    agree = 0
    present = 0
    for name, row in phase1.items():
        if not isinstance(row, dict) or not row:
            continue
        mdir = str(row.get("final_direction", "")).strip().lower()
        if mdir not in ("home", "draw", "away"):
            mdir = _score_direction(_score_from_candidate(row.get("predicted_score", ""))) or ""
        if not mdir:
            continue
        present += 1
        if mdir == final_direction:
            agree += 1
    if present == 0:
        return None, 0
    return agree, present


def _legacy_model_analysis(ai_r: Dict[str, Any], model_name: str) -> str:
    phase1 = ai_r.get("phase1_model_outputs", {}) if isinstance(ai_r.get("phase1_model_outputs"), dict) else {}
    row = phase1.get(model_name, {}) if isinstance(phase1.get(model_name), dict) else {}
    if row:
        reason = str(row.get("reason", "")).strip()
        if reason:
            return reason[:3000]
        rec = row.get("recommendation", {}) if isinstance(row.get("recommendation"), dict) else {}
        why = str(rec.get("why_recommended", "")).strip()
        if why:
            return why[:3000]
    st = ai_r.get("phase1_status", {}) if isinstance(ai_r.get("phase1_status"), dict) else {}
    mst = st.get(model_name, {}) if isinstance(st.get(model_name), dict) else {}
    detail = str(mst.get("status", "")).strip()
    if detail and detail not in ("ok",):
        return f"该模型本轮未返回可展示分析(失败状态: {detail}；已自动重试)。最终结果以AI终审为准。"
    return "该模型本轮未返回可展示分析；最终结果以AI终审为准。"


def _adapt_legacy_prediction(ai_r: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    engine = prediction_engine()
    if not ai_r:
        return _abstain_prediction("AI全部失败或最终弃权")
    if ai_r.get("predicted_score") == "弃权" or ai_r.get("final_direction") == "abstain":
        reason = str((ai_r.get("validation_warnings") or ["AI全部失败或最终弃权"])[0])
        return _merge_abstain_analysis(_abstain_prediction(reason), ai_r, reason)

    _protocol_enforce_prediction(ai_r)
    score = ai_r.get("predicted_score", "弃权")
    direction = ai_r.get("final_direction", _score_direction(score) or "draw")
    pct = _direction_pct_display(ai_r.get("direction_probs", {}))
    rec = ai_r.get("recommendation", {}) if isinstance(ai_r.get("recommendation"), dict) else {}
    tier = str(rec.get("tier", "D")).upper()
    # P0-2: 信心经验校准层(军规: 只降推荐等级, 不改方向不改比分)
    _raw_conf = int(_clip(_f(rec.get("bet_confidence", max(pct.values()) if pct else 0), 0), 0, 100))
    _calibrated_conf = _raw_conf
    _calib_tier_reason = ""
    if engine.get_calibrator is not None:
        try:
            _calibrated_conf = engine.get_calibrator().calibrate(_raw_conf)
            if engine._conf_tier_guard is not None:
                _guarded, _calib_tier_reason = engine._conf_tier_guard(tier, _calibrated_conf)
                tier = _guarded
        except Exception:  # pragma: no cover
            _calibrated_conf = _raw_conf
    is_ai_recommended = bool(rec.get("is_recommended", False)) and _min_tier_ok(tier)
    top_candidates = []
    for cand in ai_r.get("top3", [])[:8]:
        if isinstance(cand, dict):
            sc = _score_from_candidate(cand)
            if _parse_score(sc)[0] is not None:
                top_candidates.append((sc, _prob_to_float(cand.get("prob"))))
    gmin, gmax, scenario = _goal_range_from_score(score)
    h, a = _parse_score(score)
    total_goals = (h or 0) + (a or 0) if h is not None and a is not None else 0
    # P0-1: 大小球独立判定头(用a0-a7市场进球曲线), 不再被主比分总球数机械绑架
    ou_head = derive_ou_head(match_obj, score, goal_range=(gmin, gmax))
    # P0-3: 尾部比分释放 —— 深盘+市场压尾时扩候选簇+上修总球上界(不改AI主比分/方向)
    # 审计修复 2026-07-07: 新增中盘尾部 + 非鱼腩冷门走廊; tail_scores空数组修复
    tail = derive_tail_risk(match_obj)
    mid_tail = derive_mid_tail_risk(match_obj)
    upset_corridor = detect_non_minnow_upset_corridor(match_obj)
    # 深盘尾部注入
    if tail["tail_risk"]:
        _cand_scores = {c[0] for c in top_candidates}
        for _tsc in tail["tail_scores"]:
            if _tsc not in _cand_scores:
                _todd = get_market_odds_for_score(match_obj, _tsc)
                top_candidates.append((_tsc, None))  # market tail candidate: model probability unknown
                _cand_scores.add(_tsc)
                break
    # 中盘尾部注入
    if mid_tail.get("mid_tail_risk"):
        _cand_scores = {c[0] for c in top_candidates}
        for _tsc in mid_tail.get("mid_tail_scores", []):
            if _tsc not in _cand_scores:
                _todd = get_market_odds_for_score(match_obj, _tsc)
                top_candidates.append((_tsc, None))  # market tail candidate: model probability unknown
                _cand_scores.add(_tsc)
                break
    # 总球预期/区间上界跟随市场曲线P50(只放不收; 主比分本身不动)
    _p50_depth = tail.get("tail_p50_total")
    if not (isinstance(_p50_depth, int) and _p50_depth > total_goals):
        if mid_tail.get("mid_tail_scores"):
            _temp_p50 = 0
            for _s in mid_tail["mid_tail_scores"]:
                try:
                    _parts = _s.split("-")
                    _tg = int(_parts[0]) + int(_parts[1])
                    if _tg > _temp_p50:
                        _temp_p50 = _tg
                except (ValueError, IndexError, TypeError):
                    pass
            if _temp_p50 > total_goals:
                total_goals = _temp_p50
                gmax = max(gmax, min(_temp_p50 + 1, 8))
        _p50 = _p50_depth
    else:
        _p50 = _p50_depth
    if isinstance(_p50, int) and _p50 > total_goals:
        total_goals = _p50
    if isinstance(_p50, int) and _p50 + 1 > gmax:
        gmax = min(_p50 + 1, 8)
    # 全部尾部比分列表(供候选)
    all_tail_scores = _derived_tail_scores_all(match_obj)
    final_odds = get_market_odds_for_score(match_obj, score)
    market_implied = round(100.0 / final_odds, 3) if final_odds > 1.05 else None
    warnings = [w for w in list(ai_r.get("validation_warnings", [])) if "missing_published_at" not in str(w)]

    web_research = ai_r.get("web_research", {}) if isinstance(ai_r.get("web_research"), dict) else {}
    money_flow = ai_r.get("money_flow", {}) if isinstance(ai_r.get("money_flow"), dict) else {}
    market_interpretation = ai_r.get("market_interpretation", {}) if isinstance(ai_r.get("market_interpretation"), dict) else {}
    contextual_logic = ai_r.get("contextual_logic", {}) if isinstance(ai_r.get("contextual_logic"), dict) else {}
    anchor_audit = ai_r.get("anchor_audit", {}) if isinstance(ai_r.get("anchor_audit"), dict) else {}

    evidences = [
        "AI-NATIVE：本地不做足球预测判断；方向、比分、Top4等级均来自 AI 输出。",
        "ANCHOR-AUDIT：本地只提供0-0/1-1/总进球/让球盘/联赛风格事实锚点，AI必须在anchor_audit中解释。",
        "SOURCE-AUDIT：本轮以实际采集证据为准，模型自述联网不代表已检索。",
        "LOCAL PROTOCOL ONLY：本地只修字段闭环，如 goal_band/btts 与比分一致，不改变足球观点。",
        f"final_model={ai_r.get('source_model')} phase={ai_r.get('source_phase')} score={score} direction={direction}",
        "anchor_audit:" + _json_compact(anchor_audit, 1500),
        "market_interpretation:" + _json_compact(market_interpretation, 1200),
        "money_flow:" + _json_compact(money_flow, 1200),
        "contextual_logic:" + _json_compact(contextual_logic, 1200),
        "web_research:" + _json_compact(web_research, 1200),
        "recommendation:" + _json_compact(rec, 1200),
    ]

    return {
        "predicted_score": score,
        "predicted_label": _score_display_label(score, direction),
        "result": _direction_cn(direction),
        "display_direction": _direction_cn(direction),
        "final_direction": direction,
        "raw_ai_direction": ai_r.get("raw_ai_direction", direction),
        "score_implied_direction": _score_direction(score),
        "dir_score_conflict": any("dir_score_conflict" in w or "protocol_direction_fixed" in w for w in warnings),
        "is_abstain": False,
        "is_score_others": _score_display_label(score, direction) in ("胜其他", "平其他", "负其他"),
        "direction_probs": copy.deepcopy(ai_r.get("direction_probs", {})),
        "probabilities_available": not ai_r.get("direction_probs", {}).get("_synthetic_probs", False) and sum(pct.values()) > 0,
        "top3": copy.deepcopy(ai_r.get("top3", [])),
        "home_win_pct": pct.get("home", 0.0),
        "draw_pct": pct.get("draw", 0.0),
        "away_win_pct": pct.get("away", 0.0),
        "confidence": int(_clip(_f(rec.get("bet_confidence", max(pct.values()) if pct else 0), 0), 0, 100)),
        "confidence_meaning": "AI recommendation.bet_confidence，非历史校准命中率；本地不改概率。",
        "calibrated_confidence": _calibrated_conf,
        "calibrated_confidence_meaning": "P0-2经验校准值(按信心band历史命中率+贝叶斯收缩)；tier据此只降不升。",
        "calibration_tier_reason": _calib_tier_reason,
        "risk_level": rec.get("risk_level", "medium"),
        "goal_band": ai_r.get("goal_band", _score_goal_band(score)),
        "btts": ai_r.get("btts", _score_btts(score)),
        "btts_ai": ai_r.get("btts", _score_btts(score)),
        "both_score": "是" if _score_btts(score) == "yes" else "否",
        "over_under_2_5": ou_head["over_under_2_5"] if ou_head["over_under_2_5"] is not None else ("大" if total_goals >= 3 else "小"),
        "ou_market_prob_over": ou_head["ou_market_prob_over"],
        "ou_score_conflict": ou_head["ou_score_conflict"],
        "ou_source": ou_head["ou_source"],
        "ou_display": ou_head.get("ou_display", ""),
        "tail_risk": tail["tail_risk"],
        "tail_side": tail["tail_side"],
        "tail_scores": tail["tail_scores"],
        "tail_p50_total": tail["tail_p50_total"],
        "mid_tail_risk": mid_tail["mid_tail_risk"],
        "mid_tail_side": mid_tail["mid_tail_side"],
        "mid_tail_scores": mid_tail["mid_tail_scores"],
        "mid_tail_level": mid_tail["mid_tail_level"],
        "upset_corridor": upset_corridor["upset_corridor"],
        "upset_evidence": upset_corridor["upset_evidence"],
        "upset_scores": upset_corridor["upset_scores"],
        "all_tail_scores": all_tail_scores,
        "expected_total_goals": total_goals,
        "goal_range": (gmin, gmax),
        "scenario": scenario,
        "recommendation": rec,
        "recommendation_tier": tier,
        "recommend_gate_pass": is_ai_recommended,
        "recommend_gate_reasons": [] if is_ai_recommended else ["ai_not_recommended_or_below_min_tier"],
        "safe_top_gate_score": _f(rec.get("bet_confidence", 0), 0),
        "overall_selection_score": _f(rec.get("bet_confidence", 0), 0),
        "direction_selection_score": _f(rec.get("bet_confidence", 0), 0),
        "score_shape_score": _f(rec.get("bet_confidence", 0), 0),
        "direction_tier": tier,
        "score_tier": tier,
        "recommendation_downgrade_reasons": [],
        "top_score_candidates": top_candidates,
        "unified_matrix_top_scores": top_candidates,
        "score_model_prob": next((prob for candidate, prob in top_candidates if candidate == score), None),
        "score_market_odds": final_odds,
        "score_market_implied_pct": market_implied,
        "anchor_audit": anchor_audit,
        "market_interpretation": market_interpretation,
        "money_flow": money_flow,
        "contextual_logic": contextual_logic,
        "rejected_cases": ai_r.get("rejected_cases", {}),
        "web_research": web_research,
        "final_web_audit": ai_r.get("final_web_audit", {}),
        "data_quality": ai_r.get("data_quality", {}),
        "ai_native_reason": ai_r.get("reason", ""),
        "validation_warnings": list(dict.fromkeys(warnings)),
        "bayesian_evidences": evidences,
        "bayesian_prior": {},
        "override_triggered": False,
        "traps_detected": [],
        "trap_count": 0,
        "trap_severity": 0,
        "trap_details": [],
        "trap_flags": {},
        "fair_1x2": {},
        "fair_1x2_method": "disabled_ai_native_web",
        "market_overround": 0.0,
        "raw_implied_1x2": {},
        "crs_shape": "raw_correct_score_odds_only_no_local_crs_matrix",
        "crs_moments": {},
        "crs_margin": 0.0,
        "crs_coverage": 0.0,
        "crs_implied_probs": {},
        "crs_low_rank_info": {},
        "unified_goal_probs": {},
        "fair_1x2_pack": {},
        "mixed_target_dir": {},
        "unified_source": "ai_native_web_anchor_audit",
        "decision_source": f"ai_native:{ai_r.get('source_model')}:{ai_r.get('source_phase')}",
        "ai_authority_mode": "ai_native_web_no_local_football_judgement",
        "ev_note": "disabled_local_ev_no_local_probability",
        "suggested_kelly": 0.0,
        "edge_vs_market": 0.0,
        "is_value": False,
        "smart_money_signal": str(money_flow.get("evidence", ""))[:1000],
        "smart_signals": rec.get("risk_tags", []),
        "sharp_detected": str(money_flow.get("sharp_money_direction", "unclear")) not in ("", "unclear", "none"),
        "sharp_dir": money_flow.get("sharp_money_direction", "unclear"),
        "sharp_conflict": False,
        "sharp_unresolved": False,
        "sharp_audit": money_flow,
        "score_market_evidence": market_interpretation,
        "score_market_gate_pass": None,
        "score_market_alignment": None,
        "sharp_clearance_score": None,
        "cold_door": {"is_cold_door": upset_corridor["upset_corridor"], "strength": 2 if upset_corridor["upset_corridor"] else 0, "level": "AI-native + locally_confirmed_non_minnow_corridor" if upset_corridor["upset_corridor"] else "AI-native", "signals": rec.get("risk_tags", []) + (["non_minnow_upset_corridor"] if upset_corridor["upset_corridor"] else []), "sharp_confirmed": str(money_flow.get("sharp_money_direction", "unclear")) not in ("", "unclear", "none"), "dark_verdict": ""},
        "xG_home": "?",
        "xG_away": "?",
        "bookmaker_implied_home_xg": "?",
        "bookmaker_implied_away_xg": "?",
        "over_2_5": None,
        "fair_dir": None,
        "shin_dir": None,
        "actual_handicap_signed": None,
        "theoretical_handicap_signed": None,
        "gpt_score": _legacy_model_score(ai_r, "gpt", score),
        "gpt_analysis": _legacy_model_analysis(ai_r, "gpt"),
        "grok_score": _legacy_model_score(ai_r, "grok", score),
        "grok_analysis": _legacy_model_analysis(ai_r, "grok"),
        "gemini_score": score if ai_r.get("source_model") == "gemini" else _legacy_model_score(ai_r, "gemini", score),
        "gemini_analysis": ai_r.get("reason", "")[:3000] if ai_r.get("source_model") == "gemini" else _legacy_model_analysis(ai_r, "gemini"),
        "final_referee_score": score,
        "final_referee_analysis": ai_r.get("reason", "")[:3000],
        "claude_score": "弃用",
        "claude_analysis": "Claude 已淘汰：当前版本由 Gemini 终审裁判。",
        "final_ai_score": score,
        "final_ai_analysis": ai_r.get("reason", "")[:3000],
        "ai_abstained": [],
        "ai_avg_confidence": _f(rec.get("bet_confidence", 0), 0),
        "ai_call_status": copy.deepcopy(ai_r.get("ai_call_status", {})),
        "ai_result_files": dict(engine.AI_RESULT_FILES),
        "ai_run_metadata": dict(engine._LAST_AI_RUN_METADATA),
        # 2026-07-02 内容修: 原硬编码None致前端"X/N模型一致"失效。
        # 按在场phase1模型与终审方向一致数计; 缺席模型(如GPT 524)不虚增分母。
        "model_consensus": _compute_model_consensus(ai_r, direction)[0],
        "total_models": _compute_model_consensus(ai_r, direction)[1],
        "refined_poisson": {},
        "poisson": {},
        "elo": {},
        "random_forest": {},
        "gradient_boost": {},
        "neural_net": {},
        "logistic": {},
        "svm": {},
        "knn": {},
        "dixon_coles": {},
        "bradley_terry": {},
        "home_form": {},
        "away_form": {},
        "handicap_signal": "",
        "odds_movement": {},
        "vote_analysis": {},
        "h2h_blood": {},
        "crs_analysis": {},
        "ttg_analysis": {},
        "halftime": {},
        "pace_rating": "",
        "kelly_home": {},
        "kelly_away": {},
        "odds": {},
        "experience_analysis": {"mode": "removed_no_local_experience_cards"},
        "pro_odds": {},
        "asian_handicap_probs": {},
        "top_scores": [],
        "engine_version": engine.ENGINE_VERSION,
        "engine_architecture": engine.ENGINE_ARCHITECTURE,
    }

    # v26新增：应用比分选择引擎v2 (解决"全是2-1"问题)
    if engine.SCORE_SELECTOR_V2_ENABLED:
        try:
            pred = _apply_score_selector_v2(pred, match_obj, ai_r)
        except Exception as e:
            warnings = pred.get("validation_warnings", [])
            if not isinstance(warnings, list):
                warnings = []
            warnings.append(f"score_selector_v2_error:{str(e)[:100]}")
            pred["validation_warnings"] = warnings

    return pred


def _apply_score_selector_v2(pred: Dict[str, Any], match_obj: Dict[str, Any], ai_r: Dict[str, Any]) -> Dict[str, Any]:
    """
    v26新增：应用智能比分选择引擎v2

    核心改进：
    - 基于场景识别（碾压/大球/防守/均势）动态选择比分
    - 不再"最低赔率=最低比分"的保守逻辑
    - 解决"全是2-1"的根本问题
    """
    # 没有选择器能读取的赛事信息时，保留已有的比分。
    engine = prediction_engine()
    inputs = ("league", "give_ball", "strength_diff", "sp_home", "sp_away", "a4", "a5")
    if not any(match_obj.get(key) not in (None, "") for key in inputs):
        return pred
    direction = pred.get("final_direction", "draw")
    ai_top3 = pred.get("top3", [])

    # 记录原始比分
    old_score = pred.get("predicted_score", "")

    # 使用新引擎选择比分
    new_score, context_info = engine.select_final_score_v2(match_obj, direction, ai_top3)

    # 更新比分
    pred["predicted_score"] = new_score
    pred["score_selector_v2_used"] = True
    pred["score_selection_context"] = context_info

    # 添加审计信息
    warnings = pred.get("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    warnings.append(
        f"score_selector_v2:old={old_score}→new={new_score}|type={context_info['match_type']}|"
        f"attack={context_info['attack_score']}|goals={context_info['expected_goals']}"
    )
    pred["validation_warnings"] = warnings

    # 更新相关字段
    try:
        pred["goal_band"] = _score_goal_band(new_score)
        pred["btts"] = _score_btts(new_score)
    except (TypeError, ValueError):
        pass

    # 更新top3首位为新比分
    if isinstance(pred.get("top3"), list) and pred["top3"]:
        top3 = pred["top3"]
        if isinstance(top3[0], dict):
            top3[0]["score"] = new_score
            top3[0]["logic"] = f"score_selector_v2_{context_info['match_type']}"

    return pred


def _analysis_from_phase1(ai_r: Dict[str, Any]) -> Dict[str, Any]:
    phase1 = ai_r.get("phase1_model_outputs", {}) if isinstance(ai_r.get("phase1_model_outputs"), dict) else {}
    # Prefer a successfully parsed analyst row for display only. This must never
    # decide final score/direction when final referee is missing.
    for name in ["market_history", "context_risk", "gpt"]:
        row = phase1.get(name) if isinstance(phase1.get(name), dict) else None
        if row:
            return row
    return {}


def _merge_abstain_analysis(pred: Dict[str, Any], ai_r: Dict[str, Any], reason: str) -> Dict[str, Any]:
    engine = prediction_engine()
    if not isinstance(pred, dict) or not isinstance(ai_r, dict):
        return pred
    phase1 = ai_r.get("phase1_model_outputs", {}) if isinstance(ai_r.get("phase1_model_outputs"), dict) else {}
    display_row = _analysis_from_phase1(ai_r)

    # Keep abstain/no-bet semantics immutable. Only restore analysis/display fields.
    pred.update({
        "predicted_score": "弃权",
        "predicted_label": "弃权",
        "result": "弃权",
        "display_direction": "弃权",
        "final_direction": "abstain",
        "is_abstain": True,
        "confidence": 0,
        "recommend_gate_pass": False,
        "decision_source": "ai_abstain_final_referee_missing_analysis_preserved",
        "ai_authority_mode": "ai_native_web_no_local_football_judgement",
    })
    rec = pred.get("recommendation", {}) if isinstance(pred.get("recommendation"), dict) else {}
    tags = list(rec.get("risk_tags", [])) if isinstance(rec.get("risk_tags"), list) else []
    tags.append(reason)
    pred["recommendation"] = {
        "tier": "D",
        "is_recommended": False,
        "top4_priority": 999,
        "bet_confidence": 0,
        "risk_level": "high",
        "risk_tags": list(dict.fromkeys(str(x) for x in tags if str(x).strip())),
        "why_recommended": "终审缺失，禁止输出比分；仅保留初审分析供审计。",
    }
    pred["recommendation_tier"] = "D"
    pred["recommend_gate_reasons"] = list(dict.fromkeys([reason] + list(pred.get("recommend_gate_reasons", []))))

    for k in [
        "role_reports", "phase1_model_outputs", "critic_reports_by_model", "validation_warnings",
        "score_cluster_audit", "sharp_money_audit", "recommendation_components",
        "risk_score_candidates", "tail_risk_flags", "confidence_downgrade_reason",
        "market_audit", "goal_market_audit", "market_conflicts", "candidate_scores",
        "public_heat_audit", "packet_news_risk_audit", "trap_candidates", "final_score_audit",
        "family_debate",
    ]:
        if ai_r.get(k) not in (None, {}, []):
            pred[k] = ai_r.get(k)

    for k in [
        "anchor_audit", "market_interpretation", "money_flow", "contextual_logic",
        "rejected_cases", "web_research", "final_web_audit", "data_quality",
    ]:
        v = ai_r.get(k)
        if v in (None, {}, []) and display_row:
            v = display_row.get(k)
        if v not in (None, {}, []):
            pred[k] = v

    # Legacy fields consumed by the current front-end cards. These are explicitly
    # labelled as analyst/initial-review output, not final referee predictions.
    final_reason = str(ai_r.get("reason", reason))[:3000]
    pred["final_referee_score"] = "弃权"
    pred["final_referee_analysis"] = final_reason or "终审缺失：禁止输出最终比分。"
    pred["final_ai_score"] = "弃权"
    pred["final_ai_analysis"] = final_reason or "GPT终审缺失；仅展示初审。"
    for name in ["gpt"]:
        row = phase1.get(name) if isinstance(phase1.get(name), dict) else {}
        score = _score_from_candidate(row.get("predicted_score", "")) if row else ""
        pred[f"{name}_score"] = score if _parse_score(score)[0] is not None else "初审无有效比分"
        pred[f"{name}_analysis"] = _legacy_model_analysis(ai_r, name)
    pred["bayesian_evidences"] = [
        "终审缺失：本地按AI-native安全规则弃权，不恢复任何本地/phase1比分。",
        "以下分析来自可解析的 phase1 初审，仅用于赛前审计展示，不构成最终预测。",
        "final_referee_missing_no_phase1_fallback",
    ]
    if display_row:
        pred["bayesian_evidences"].extend([
            "phase1_display_source:" + str(display_row.get("source_model", "unknown")),
            "phase1_reason:" + str(display_row.get("reason", ""))[:1200],
        ])
    pred["ai_call_status"] = dict(engine.AI_CALL_STATUS)
    pred["ai_run_metadata"] = dict(engine._LAST_AI_RUN_METADATA)
    pred["engine_version"] = engine.ENGINE_VERSION
    pred["engine_architecture"] = engine.ENGINE_ARCHITECTURE
    return pred


def _abstain_prediction(reason: str = "AI全失败，AI-native模式不使用本地足球兜底") -> Dict[str, Any]:
    engine = prediction_engine()
    return {
        "predicted_score": "弃权",
        "predicted_label": "弃权",
        "result": "弃权",
        "display_direction": "弃权",
        "final_direction": "abstain",
        "is_abstain": True,
        "home_win_pct": 0.0,
        "draw_pct": 0.0,
        "away_win_pct": 0.0,
        "confidence": 0,
        "confidence_meaning": "AI-native 模式：AI失败即弃权，不使用本地预测兜底",
        "risk_level": "高",
        "goal_range": (0, 0),
        "recommendation": {"tier": "D", "is_recommended": False, "top4_priority": 999, "bet_confidence": 0, "risk_level": "high", "risk_tags": [reason], "why_recommended": "弃权"},
        "recommendation_tier": "D",
        "recommend_gate_pass": False,
        "recommend_gate_reasons": [reason],
        "top_score_candidates": [],
        "bayesian_evidences": [reason],
        "decision_source": "ai_abstain_no_local_football_fallback",
        "ai_authority_mode": "ai_native_web_no_local_football_judgement",
        "ai_call_status": dict(engine.AI_CALL_STATUS),
        "ai_run_metadata": dict(engine._LAST_AI_RUN_METADATA),
        "engine_version": engine.ENGINE_VERSION,
        "engine_architecture": engine.ENGINE_ARCHITECTURE,
    }
