"""Compile the production score-policy packet and historical market evidence."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .prediction_utils import (
        BIG_GOAL_SLOPE_THRESHOLD, BIG_GOAL_TAIL_A6_MAX, BIG_GOAL_TAIL_A7_MAX, CRS_FULL_MAP, HFTF_MAP,
        LEAGUE_STYLE_RESEARCH_HINTS, SCORE_OTHERS_AWAY, SCORE_OTHERS_DRAW, SCORE_OTHERS_HOME,
        STANDARD_TOTAL_GOAL_ODDS, VALID_DIRS, _as_dict, _as_list, _exists, _f, _i,
        _normalize_score_text, _parse_score, _score_btts, _score_direction, _score_goal_band,
        _score_total, _strip_output_fields, prediction_engine,
    )
else:
    from prediction_utils import (
        BIG_GOAL_SLOPE_THRESHOLD, BIG_GOAL_TAIL_A6_MAX, BIG_GOAL_TAIL_A7_MAX, CRS_FULL_MAP, HFTF_MAP,
        LEAGUE_STYLE_RESEARCH_HINTS, SCORE_OTHERS_AWAY, SCORE_OTHERS_DRAW, SCORE_OTHERS_HOME,
        STANDARD_TOTAL_GOAL_ODDS, VALID_DIRS, _as_dict, _as_list, _exists, _f, _i,
        _normalize_score_text, _parse_score, _score_btts, _score_direction, _score_goal_band,
        _score_total, _strip_output_fields, prediction_engine,
    )


def get_market_odds_for_score(match_obj: Dict[str, Any], score: str) -> float:
    score = _normalize_score_text(score)
    key = CRS_FULL_MAP.get(score)
    if key:
        return _f(match_obj.get(key, 0))
    if score in SCORE_OTHERS_HOME or score in ("胜其他", "9-0"):
        return _f(match_obj.get("crs_win", 0))
    if score in SCORE_OTHERS_DRAW or score in ("平其他", "9-9"):
        return _f(match_obj.get("crs_same", 0))
    if score in SCORE_OTHERS_AWAY or score in ("负其他", "0-9"):
        return _f(match_obj.get("crs_lose", 0))
    return 0.0


def derive_market_goal_curve(match_obj: Dict[str, Any]) -> Optional[Dict[int, float]]:
    """a0-a7 总进球赔率 -> 去水归一的市场进球概率曲线 {0: p0, ..., 7: p7+}。

    纯市场事实反推, 不做足球判断。赔率无效(≤1.01)的档位按0概率处理;
    有效档位不足4个视为数据不可用, 返回 None。
    """
    if not isinstance(match_obj, dict):
        return None
    raw: Dict[int, float] = {}
    valid = 0
    for g in range(8):
        odd = _f(match_obj.get(f"a{g}"), 0.0)
        if odd > 1.01:
            raw[g] = 1.0 / odd
            valid += 1
        else:
            raw[g] = 0.0
    if valid < 4:
        return None
    total = sum(raw.values())
    if total <= 0:
        return None
    return {g: p / total for g, p in raw.items()}


def derive_ou_head(
    match_obj: Dict[str, Any],
    predicted_score: str,
    goal_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """独立大小球判定。返回 {over_under_2_5, ou_market_prob_over, ou_score_conflict, ou_source}。

    判定规则:
      1. 市场曲线可用: P(总进球>=3) 明显偏离 0.5 (±0.05 外) → 直接按市场;
         临界区 (0.45~0.55) 用 AI goal_range 中点做 tiebreak, 无 goal_range 则按比分总球。
      2. 市场曲线不可用: 回退旧逻辑 (比分总球 >=3 为大) —— 向后兼容。
      3. 弃权比分: OU 输出 None。
    冲突标记: 独立判定与比分隐含 OU 不一致时 ou_score_conflict=True (仅标签, 不改比分)。
    """
    h, a = _parse_score(predicted_score)
    if h is None or a is None:
        return {
            "over_under_2_5": None,
            "ou_market_prob_over": None,
            "ou_score_conflict": False,
            "ou_source": "abstain",
            "ou_display": "",
        }
    score_total = h + a
    score_ou = "大" if score_total >= 3 else "小"

    curve = derive_market_goal_curve(match_obj)
    if curve is None:
        return {
            "over_under_2_5": score_ou,
            "ou_market_prob_over": None,
            "ou_score_conflict": False,
            "ou_source": "score_fallback",
            "ou_display": f"{score_ou}球(依比分口径)",
        }

    p_over = round(sum(p for g, p in curve.items() if g >= 3), 4)
    # 阈值0.5支点(38场回放最优); 仅窄带[0.48,0.52]真五五开时才用AI倾向tiebreak
    if p_over > 0.52:
        ou = "大"
        source = "market"
    elif p_over < 0.48:
        ou = "小"
        source = "market"
    else:
        # 临界区: 用 AI goal_range 倾向 tiebreak, 缺失则退回比分口径
        if goal_range and len(goal_range) == 2:
            mid = (_f(goal_range[0]) + _f(goal_range[1])) / 2.0
            ou = "大" if mid >= 2.5 else "小"
            source = "goal_range_tiebreak"
        else:
            ou = score_ou
            source = "score_tiebreak"
    conflict = ou != score_ou
    if conflict:
        # 2026-07-02: 冲突时给前端可读协调文案, 避免"比分2-0却判大"裸矛盾误导。
        # 军规: 只解释分歧, 不改比分/方向。
        display = f"市场倾向{ou}球(与比分{predicted_score}存在分歧, 以AI比分为主)"
    else:
        display = f"{ou}球"
    return {
        "over_under_2_5": ou,
        "ou_market_prob_over": p_over,
        "ou_score_conflict": conflict,
        "ou_source": source,
        "ou_display": display,
    }


_TAIL_SCORE_KEYS_HOME = [("4-0", "w40"), ("4-1", "w41"), ("5-0", "w50"), ("5-1", "w51"), ("4-2", "w42"), ("5-2", "w52")]


_TAIL_SCORE_KEYS_AWAY = [("0-4", "l04"), ("1-4", "l14"), ("0-5", "l05"), ("1-5", "l15"), ("2-4", "l24"), ("2-5", "l25")]


_TAIL_ODDS_MAX = 26.0


_TAIL_HANDICAP_MIN = 1.5   # 深盘大比分尾部 (4+球) ———— 审计修复 2026-07-07


_MID_TAIL_HANDICAP_MIN = 0.75   # 中等盘口尾部 (3+球)


_MID_TAIL_ODDS_MAX = 18.0       # 中等尾部赔率阈值


_MID_TAIL_SCORE_KEYS_HOME = [
    ("3-0", "w30"), ("3-1", "w31"), ("4-0", "w40"), ("4-1", "w41"),
    ("3-2", "w32"), ("4-2", "w42"), ("5-0", "w50"),
]


_MID_TAIL_SCORE_KEYS_AWAY = [
    ("0-3", "l03"), ("1-3", "l13"), ("0-4", "l04"), ("1-4", "l14"),
    ("2-3", "l23"), ("2-4", "l24"), ("0-5", "l05"),
]


def derive_tail_risk(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """深盘 + 尾部比分赔率被压低 → 大比分尾部风险信号(纯市场事实, 不做足球判断)。

    触发条件(全部满足):
      1. 让球盘绝对值 >= 1.5 (深盘强弱悬殊)
      2. 某一方尾部比分(4+球)中至少2个赔率 <= 26.0 (市场压尾=真实信号)
    方向不靠让球盘符号约定(数据源里主让=负, 且现有anchor有歧义), 纯由"哪边尾部被压低"决定。
    输出: tail_risk / tail_side / tail_scores(按赔率升序, 最多3个) / tail_p50_total(市场曲线中位总球)
    """
    line = _parse_handicap_value(match_obj.get("give_ball", match_obj.get("handicap", match_obj.get("rq", ""))))
    out = {"tail_risk": False, "tail_side": "", "tail_scores": [], "tail_p50_total": None}
    if line is None or abs(line) < _TAIL_HANDICAP_MIN:
        return out
    def _compressed(keys):
        out2 = []
        for sc, key in keys:
            odd = _f(match_obj.get(key), 0.0)
            if 1.01 < odd <= _TAIL_ODDS_MAX:
                out2.append((odd, sc))
        out2.sort()
        return out2
    home_comp = _compressed(_TAIL_SCORE_KEYS_HOME)
    away_comp = _compressed(_TAIL_SCORE_KEYS_AWAY)
    # 哪边尾部被压得更狠(数量优先, 同数量比最低赔)选哪边
    def _score_side(c):
        return (len(c), -c[0][0]) if c else (0, 0)
    if _score_side(home_comp) >= _score_side(away_comp):
        side, compressed = "home", home_comp
    else:
        side, compressed = "away", away_comp
    if len(compressed) < 2:
        return out
    curve = derive_market_goal_curve(match_obj)
    p50 = None
    if curve:
        acc = 0.0
        for g in range(8):
            acc += curve.get(g, 0.0)
            if acc >= 0.5:
                p50 = g
                break
    out.update({
        "tail_risk": True,
        "tail_side": side,
        "tail_scores": [sc for _, sc in compressed[:3]],
        "tail_p50_total": p50,
    })
    return out


def _derived_tail_scores_all(match_obj: Dict[str, Any]) -> List[str]:
    """收集所有可能的尾部比分(不限触发阈值), 供risk_score_candidates默认填充."""
    scores = set()
    for keys in (_TAIL_SCORE_KEYS_HOME, _TAIL_SCORE_KEYS_AWAY,
                 _MID_TAIL_SCORE_KEYS_HOME, _MID_TAIL_SCORE_KEYS_AWAY):
        for sc, key in keys:
            odd = _f(match_obj.get(key), 0.0)
            if 1.01 < odd <= 50.0:
                scores.add(sc)
    return sorted(scores)


def derive_mid_tail_risk(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """中等盘口尾部风险检测 (盘口0.75-1.49, 3+球尾部).
    与深盘derive_tail_risk互补, 捕获巴西vs挪威型中强队爆冷.
    """
    line = _parse_handicap_value(match_obj.get("give_ball", match_obj.get("handicap", match_obj.get("rq", ""))))
    out = {"mid_tail_risk": False, "mid_tail_side": "", "mid_tail_scores": [], "mid_tail_level": ""}
    if line is None or abs(line) < _MID_TAIL_HANDICAP_MIN or abs(line) >= _TAIL_HANDICAP_MIN:
        return out

    def _compressed(keys):
        out2 = []
        for sc, key in keys:
            odd = _f(match_obj.get(key), 0.0)
            if 1.01 < odd <= _MID_TAIL_ODDS_MAX:
                out2.append((odd, sc))
        out2.sort()
        return out2

    home_comp = _compressed(_MID_TAIL_SCORE_KEYS_HOME)
    away_comp = _compressed(_MID_TAIL_SCORE_KEYS_AWAY)

    def _score_side(c):
        return (len(c), -c[0][0]) if c else (0, 0)

    if _score_side(home_comp) >= _score_side(away_comp):
        side, compressed = "home", home_comp
    else:
        side, compressed = "away", away_comp
    if len(compressed) < 2:
        return out
    out.update({
        "mid_tail_risk": True,
        "mid_tail_side": side,
        "mid_tail_scores": [sc for _, sc in compressed[:3]],
        "mid_tail_level": "mid",
    })
    return out


def _score_market_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for sc, key in CRS_FULL_MAP.items():
        odd = _f(match_obj.get(key), 0.0)
        if odd > 1.01:
            rows.append({"score": sc, "odds": odd, "direction": _score_direction(sc), "total_goals": _score_total(sc)})
    rows = sorted(rows, key=lambda x: x["odds"])
    for i, r in enumerate(rows, 1):
        r["all_rank"] = i

    by_dir = {"home": [], "draw": [], "away": []}
    for r in rows:
        d = r.get("direction")
        if d in by_dir:
            by_dir[d].append(r)
    for d, arr in by_dir.items():
        for i, r in enumerate(arr, 1):
            r["direction_rank"] = i

    return {
        "available": bool(rows),
        "lowest_scores_overall": rows[:10],
        "lowest_scores_by_direction": {d: arr[:6] for d, arr in by_dir.items()},
        "coverage_count": len(rows),
    }


def _total_goal_market_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for i in range(8):
        odd = _f(match_obj.get(f"a{i}"), 0.0)
        if odd > 1.01:
            rows.append({"goals": i, "odds": odd})
    rows = sorted(rows, key=lambda x: x["odds"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return {
        "available": bool(rows),
        "lowest_total_goals": rows[:8],
        "mode_goals": rows[0]["goals"] if rows else None,
        "coverage_count": len(rows),
    }


def _half_full_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for k, lb in HFTF_MAP.items():
        odd = _f(match_obj.get(k), 0.0)
        if odd > 1.01:
            rows.append({"code": k, "label": lb, "odds": odd})
    rows.sort(key=lambda x: x["odds"])
    return {"available": bool(rows), "lowest": rows[:9], "coverage_count": len(rows)}


def _parse_handicap_value(raw: Any) -> Optional[float]:
    try:
        s = str(raw or "").strip()
        if not s:
            return None
        sign = 1.0
        if "受" in s or s.startswith("-"):
            sign = -1.0
        cn_map = [
            ("平手", 0.0), ("平/半", 0.25), ("半球", 0.5), ("半/一", 0.75),
            ("一球", 1.0), ("一/球半", 1.25), ("球半", 1.5), ("球半/两", 1.75),
            ("两球", 2.0), ("两/两半", 2.25), ("两半", 2.5), ("两半/三", 2.75), ("三球", 3.0),
        ]
        for k, v in cn_map:
            if k in s:
                return sign * v
        m = re.search(r"(-?\d+(?:\.\d+)?)(?:\s*/\s*(-?\d+(?:\.\d+)?))?", s)
        if not m:
            return None
        a = float(m.group(1))
        if m.group(2) is not None:
            b = float(m.group(2))
            val = (abs(a) + abs(b)) / 2.0
        else:
            val = abs(a)
        if s.startswith("-"):
            sign = -1.0
        return sign * val
    except Exception:
        return None


def _handicap_score_shape_templates(line_abs: float) -> Dict[str, Any]:
    if line_abs <= 0.25:
        return {"line_bucket": "level_or_quarter", "must_audit_scores": ["0-0", "1-1", "1-0", "0-1", "2-1", "1-2"], "logic": "平手/平半盘常见一球内分胜负或平局，不能机械推2-1。"}
    if line_abs <= 0.75:
        return {"line_bucket": "half_ball", "must_audit_scores": ["1-0", "2-1", "1-1", "0-0", "3-2", "2-0"], "logic": "半球附近通常对应一球边际，2-1/1-0/1-1都必须比较。"}
    if line_abs <= 1.25:
        return {"line_bucket": "one_ball", "must_audit_scores": ["1-0", "2-0", "2-1", "3-1", "1-1"], "logic": "一球盘常见赢一球或赢两球，需比较1-0/2-0/2-1。"}
    if line_abs <= 1.75:
        return {"line_bucket": "ball_and_half", "must_audit_scores": ["2-0", "3-0", "3-1", "2-1", "4-1"], "logic": "球半附近需要审计强队两球胜与三球胜，不得只给2-1。"}
    if line_abs <= 2.25:
        return {"line_bucket": "two_ball", "must_audit_scores": ["2-0", "3-0", "3-1", "4-1", "4-2"], "logic": "两球盘应审计2-0/3-0/3-1/4-2等强弱差比分。"}
    return {"line_bucket": "deep_handicap", "must_audit_scores": ["3-0", "4-0", "4-1", "5-0", "5-1", "胜其他"], "logic": "深盘需要审计穿盘、胜其他和尾部比分，但仍受总进球赔率约束。"}


def _league_style_anchor_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    league = str(match_obj.get("league", match_obj.get("cup", "")) or "")
    hits = []
    for key, info in LEAGUE_STYLE_RESEARCH_HINTS.items():
        if key in league:
            hits.append({"league_key": key, **info})
    competition_notes = []
    text = league + " " + str(match_obj.get("match_num", "")) + " " + str(match_obj.get("information", ""))[:300]
    if any(k in text for k in ["保级", "降级", "争冠", "争四", "欧战资格", "升级附加", "附加赛"]):
        competition_notes.append("存在战意/排名压力关键词，AI必须联网或结合上下文审计比赛性质。")
    if any(k in text for k in ["杯", "淘汰", "决赛", "半决赛", "欧冠", "欧联", "国王杯", "足总杯"]):
        competition_notes.append("杯赛/淘汰赛关键词出现，AI必须审计首回合/次回合/保守策略/轮换风险。")
    return {
        "league": league,
        "matched_style_hints": hits,
        "competition_notes": competition_notes,
        "ai_instruction": "这些是风格研究提示，不是本地预测结论；AI必须结合赔率、阵容、赛程、球队风格验证。",
    }


def _score_anchor_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for sc, key in CRS_FULL_MAP.items():
        odd = _f(match_obj.get(key), 0.0)
        if odd > 1.01:
            rows.append({"score": sc, "odds": odd, "direction": _score_direction(sc), "total_goals": _score_total(sc)})
    rows.sort(key=lambda x: x["odds"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i

    odds_by_score = {r["score"]: r["odds"] for r in rows}
    observations = []
    s00 = odds_by_score.get("0-0", 0.0)
    s11 = odds_by_score.get("1-1", 0.0)
    s10 = odds_by_score.get("1-0", 0.0)
    s01 = odds_by_score.get("0-1", 0.0)
    s21 = odds_by_score.get("2-1", 0.0)
    s12 = odds_by_score.get("1-2", 0.0)

    if 0 < s00 <= 11.0:
        observations.append({"anchor": "low_0_0_odds", "value": s00, "meaning_for_ai": "0-0赔率低于或接近11，必须严肃审计闷局/低比分；不能默认1-1或2-1。"})
    if 0 < s11 <= 7.5:
        observations.append({"anchor": "low_1_1_odds", "value": s11, "meaning_for_ai": "1-1赔率较低，双方进球但低总进球路径需要重点比较。"})
    if 0 < s10 <= 9.5 or 0 < s01 <= 9.5:
        observations.append({"anchor": "low_one_nil_path", "value": {"1-0": s10, "0-1": s01}, "meaning_for_ai": "1-0/0-1路径较低时，盘口可能指向一球边际而非开放大比分。"})
    if 0 < s21 <= 8.5 or 0 < s12 <= 8.5:
        observations.append({"anchor": "low_2_1_path", "value": {"2-1": s21, "1-2": s12}, "meaning_for_ai": "2-1/1-2路径低时，可以作为主流候选，但必须和0-0/1-1/1-0、总进球模态交叉。"})

    draw_rows = [r for r in rows if r["direction"] == "draw"][:4]
    low_draw_rank = [r for r in draw_rows if r.get("rank", 99) <= 8]
    if low_draw_rank:
        observations.append({"anchor": "draw_scores_in_low_rank", "value": low_draw_rank, "meaning_for_ai": "平局比分进入低赔簇，AI必须显式写出为什么选/不选平。"})

    high_tail = [r for r in rows if r.get("total_goals") is not None and r["total_goals"] >= 4 and r["odds"] <= 30][:8]
    if high_tail:
        observations.append({"anchor": "high_score_tail_compressed", "value": high_tail, "meaning_for_ai": "4球以上正确比分赔率存在压缩，AI必须检查3-2/4-1/4-2/胜其他尾部是否真实有支撑。"})

    return {
        "available": bool(rows),
        "lowest_scores_overall": rows[:12],
        "specific_odds": {"0-0": s00, "1-1": s11, "1-0": s10, "0-1": s01, "2-1": s21, "1-2": s12},
        "observations_for_ai": observations,
        "ai_instruction": "这些只是正确比分赔率锚点事实；AI必须和总进球、让球、联赛风格、新闻阵容交叉后再裁决。",
    }


def _total_goal_anchor_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    odds_by_goal = {}
    for g in range(8):
        odd = _f(match_obj.get(f"a{g}"), 0.0)
        if odd > 1.01:
            row = {"goals": g, "odds": odd, "standard_reference": STANDARD_TOTAL_GOAL_ODDS.get(g), "compression_ratio_std_div_actual": round(STANDARD_TOTAL_GOAL_ODDS.get(g, 50.0) / odd, 3) if odd > 0 else None}
            rows.append(row)
            odds_by_goal[g] = odd
    rows.sort(key=lambda x: x["odds"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i

    observations = []
    a0 = odds_by_goal.get(0, 0.0)
    a1 = odds_by_goal.get(1, 0.0)
    a2 = odds_by_goal.get(2, 0.0)
    a3 = odds_by_goal.get(3, 0.0)
    a4 = odds_by_goal.get(4, 0.0)
    a5 = odds_by_goal.get(5, 0.0)
    a6 = odds_by_goal.get(6, 0.0)
    a7 = odds_by_goal.get(7, 0.0)

    # 【读盘范式 v2.1 / 实证 175 场回归校准 20260601】判大球看整条曲线塌缩，不看 a4 单点。
    # a4>5.3 → 排除线（真实大球率仅 12.8%，按小球处理）；a4<=5.3 不再单点定大球。
    # 真信号 = 曲线斜率 a5/a4 + 超大球尾部共振（a6/a7 同步压低）。
    # 阈值校准: 1.45→1.70（175场: 召回28.6%→75%, F1 36.8%→53.8%；1.45是全表最差召回）。
    # 尾部共振豁免: a6<=11 或 a7<=14 时即使 slope 略高也释放（专治巴西6-2 a7=12 被单点诱盘误杀）。
    curve_slope = (a5 / a4) if (a4 and a5 and a4 > 0) else None
    _tail_resonance = (a6 > 0 and a6 <= BIG_GOAL_TAIL_A6_MAX) or (a7 > 0 and a7 <= BIG_GOAL_TAIL_A7_MAX)
    if a4 > 5.3:
        observations.append({"anchor": "four_goals_exclusion_line", "value": a4, "meaning_for_ai": "4球赔率>5.3（排除线）：实证真实4+大球率仅约13%，本场大球路径阻力大，AI应以0-3球小球带为主审，除非有联赛风格/资金流强反证，不要主推4+大比分。"})
    elif curve_slope is not None and curve_slope <= BIG_GOAL_SLOPE_THRESHOLD:
        observations.append({"anchor": "big_goal_curve_collapse", "value": {"a4": a4, "a5": a5, "a5_over_a4": round(curve_slope, 2)}, "meaning_for_ai": "大球曲线塌缩确认：5球赔率随4球一起被压（a5/a4<=1.70，175场实证此带真实大球率约42%，远高于32%基础率），这是整条大球簇上移的真信号，而非单点诱盘。应解除1-1/2-1小球锚定，主客对称释放大球带3-1/1-3/2-2/2-3/3-2/4-1/1-4，并结合联赛相对分位定档。"})
    elif (0 < a4 <= 5.3) and _tail_resonance:
        observations.append({"anchor": "big_goal_tail_resonance", "value": {"a4": a4, "a5": a5, "a6": a6, "a7": a7, "a5_over_a4": round(curve_slope, 2) if curve_slope else None}, "meaning_for_ai": "超大球尾部共振：a4偏低且6球/7+尾部同步被压（a6<=11 或 a7<=14），说明市场对整条超大球带防范极深，是碾压型大球的真信号（实证巴西6-2/大阪6-1此类被旧单点诱盘逻辑误杀）。应释放大球带3-1/1-3/2-2/2-3/3-2/4-1/1-4并向上审计4-2/5+尾部。"})
    elif 0 < a4 <= 5.3:
        observations.append({"anchor": "four_goals_single_point_low_caution", "value": {"a4": a4, "a5": a5}, "meaning_for_ai": "4球赔率偏低（<=5.3）但5球未同步压缩（a5/a4>1.70）且无超大球尾部共振：疑似单点诱盘，市场只压了4球这一点。不可仅凭a4低就判大球，应优先审计2-3球平衡带，只有出现联赛偏大球或资金推强队等额外共振时才谨慎释放大球。"})

    if 0 < a5 <= 8.0:
        observations.append({"anchor": "five_goals_extreme_compressed", "value": a5, "meaning_for_ai": "5球赔率极低，必须审计3-2/4-1/4-2/胜其他路径。"})
    elif 0 < a5 <= 10.0:
        observations.append({"anchor": "five_goals_mild_compressed", "value": a5, "meaning_for_ai": "5球赔率偏低，高比分尾部不能忽略，但仍需看4球/6+是否共振。"})

    if 0 < a6 <= 16.0 or 0 < a7 <= 30.0:
        observations.append({"anchor": "six_or_seven_plus_tail_compressed", "value": {"6": a6, "7+": a7}, "meaning_for_ai": "6球或7+赔率压缩，必须检查胜其他/负其他，不得只停留在2-1。"})

    small_cluster = []
    for g in [0, 1, 2]:
        if g in odds_by_goal:
            small_cluster.append({"goals": g, "odds": odds_by_goal[g], "rank": next((r["rank"] for r in rows if r["goals"] == g), None)})
    high_cluster = []
    for g in [4, 5, 6, 7]:
        if g in odds_by_goal:
            high_cluster.append({"goals": g, "odds": odds_by_goal[g], "rank": next((r["rank"] for r in rows if r["goals"] == g), None)})

    if rows and rows[0]["goals"] in (0, 1, 2):
        observations.append({"anchor": "total_goals_mode_low", "value": rows[0], "meaning_for_ai": "总进球最低赔在0-2球，低比分候选必须前置审计。"})
    if rows and rows[0]["goals"] in (4, 5, 6, 7):
        observations.append({"anchor": "total_goals_mode_high", "value": rows[0], "meaning_for_ai": "总进球最低赔在4+，高比分候选必须前置审计。"})

    return {
        "available": bool(rows),
        "lowest_total_goals": rows[:8],
        "mode_goals": rows[0]["goals"] if rows else None,
        "specific_odds": {"0": a0, "1": a1, "2": a2, "3": a3, "4": a4, "5": a5, "6": a6, "7+": a7},
        "small_cluster": small_cluster,
        "high_cluster": high_cluster,
        "observations_for_ai": observations,
        "ai_instruction": "总进球赔率只作为形态锚点；AI必须与正确比分赔率、让球盘、联赛风格、阵容新闻交叉。",
    }


def _handicap_anchor_facts(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    raw = match_obj.get("give_ball", match_obj.get("handicap", match_obj.get("rq", "")))
    val = _parse_handicap_value(raw)
    if val is None:
        return {"raw": raw, "parsed_line": None, "favorite_side_by_line_sign": "unclear", "score_shape_template": {}, "ai_instruction": "盘口无法解析，AI需自行从原始字段判断。"}
    fav = "home" if val > 0 else "away" if val < 0 else "unclear"
    tpl = _handicap_score_shape_templates(abs(val))
    # 【大球曲线塌缩注入·读盘范式v2.1 / 175场回归校准 20260602】触发条件与观察层 _total_goal_anchor_facts 严格同源：
    #   ① 曲线塌缩: a5/a4 斜率 <= BIG_GOAL_SLOPE_THRESHOLD(1.70)  （5球跟4球一起被压=整簇上移真信号）
    #   ② 尾部共振豁免: a6<=11 或 a7<=14（市场对整条超大球带防范极深=碾压型大球真信号，专治巴西6-2/大阪6-1被单点诱盘误杀）
    # a4>5.3 是排除线不注入；不看 a4 单点。常量单一真相来源，杜绝执行层与观察层阈值撕裂。
    a4 = _f(match_obj.get("a4"), 0.0)
    a5 = _f(match_obj.get("a5"), 0.0)
    a6 = _f(match_obj.get("a6"), 0.0)
    a7 = _f(match_obj.get("a7"), 0.0)
    _slope = (a5 / a4) if (a4 > 0 and a5 > 0) else None
    _tail_resonance = (a6 > 0 and a6 <= BIG_GOAL_TAIL_A6_MAX) or (a7 > 0 and a7 <= BIG_GOAL_TAIL_A7_MAX)
    _slope_collapse = (_slope is not None and _slope <= BIG_GOAL_SLOPE_THRESHOLD)
    if (a4 > 0 and a4 <= 5.3) and (_slope_collapse or _tail_resonance):
        must = list(tpl.get("must_audit_scores", []))
        for sc in BIG_GOAL_PRIMARY:
            if sc not in must:
                must.append(sc)
        tpl = dict(tpl)
        tpl["must_audit_scores"] = must
        _trigger = "曲线塌缩(a5/a4<=%.2f)" % BIG_GOAL_SLOPE_THRESHOLD if _slope_collapse else "超大球尾部共振(a6<=%g或a7<=%g)" % (BIG_GOAL_TAIL_A6_MAX, BIG_GOAL_TAIL_A7_MAX)
        tpl["big_goal_injection"] = {
            "triggered": True,
            "a4": a4,
            "a5": a5,
            "a6": a6,
            "a7": a7,
            "trigger": _trigger,
            "injected_cluster": BIG_GOAL_PRIMARY,
            "reason": "大球%s=整簇上移真信号(非单点诱盘)，强制将对称大球带并入must_audit_scores；AI必须主客对称审计，不得机械压回2-1/1-1。" % _trigger,
        }
    return {"raw": raw, "parsed_line": val, "favorite_side_by_line_sign": fav, "score_shape_template": tpl, "ai_instruction": "让球盘只提供比分形态审计模板，不代表本地预测方向。AI必须结合1X2、正确比分、总进球和外部盘口验证。"}


def _cross_anchor_questions(match_obj: Dict[str, Any]) -> List[str]:
    qs = []
    score_f = _score_anchor_facts(match_obj)
    total_f = _total_goal_anchor_facts(match_obj)
    hand_f = _handicap_anchor_facts(match_obj)
    s00 = score_f.get("specific_odds", {}).get("0-0", 0)
    s11 = score_f.get("specific_odds", {}).get("1-1", 0)
    a4 = total_f.get("specific_odds", {}).get("4", 0)
    a5 = total_f.get("specific_odds", {}).get("5", 0)
    a6 = total_f.get("specific_odds", {}).get("6", 0)
    a7 = total_f.get("specific_odds", {}).get("7+", 0)
    _slope = (a5 / a4) if (a4 and a5 and a4 > 0) else None
    _tail_reson = (a6 and a6 <= BIG_GOAL_TAIL_A6_MAX) or (a7 and a7 <= BIG_GOAL_TAIL_A7_MAX)
    mode_g = total_f.get("mode_goals")
    if 0 < s00 <= 11:
        qs.append("0-0赔率≤11：为什么不是0-0？如果选其他比分，必须解释突破闷局的证据。注意：0-0属LOW档(0-1球)，1-1属MID档(2-3球)，两者不同档，禁止拿0-0与1-1直接比赔率；必须先定LOW/MID再档内选。")
    if 0 < s11 <= 7.5:
        qs.append("1-1赔率偏低：为什么不是1-1？1-1是MID档众数比分，选它不需额外理由；若要偏离到1-2/2-1等须写出可证伪的背离理由，否则回落1-1。")
    if a4 > 5.3:
        qs.append("4球赔率>5.3（排除线）：实证真实大球率仅约13%，若选择3-1/2-2/3-2等4+比分，必须解释为何能突破4球高赔阻力；否则压回0-3球带。")
    elif (a4 and a4 <= 5.3) and (_slope is not None and _slope <= BIG_GOAL_SLOPE_THRESHOLD):
        qs.append(f"⚠大球曲线塌缩确认（a4={a4}, a5={a5}, a5/a4={round(_slope,2)}<={BIG_GOAL_SLOPE_THRESHOLD}）：5球跟着4球一起被压，是整簇上移的真信号。定档HIGH(4+)，主客对称审计大球带：3-1/1-3/2-2/3-2/2-3/4-1/1-4。【HIGH档弃精确】HIGH档无任何比分超过16%概率(175场实证)，不要勉强押准某个4+精确比分，主推“大球方向+主/客大胜方向”即可。")
    elif (a4 and a4 <= 5.3) and _tail_reson:
        qs.append(f"⚠超大球尾部共振（a4={a4}, a6={a6}, a7={a7}：a6<={BIG_GOAL_TAIL_A6_MAX}或a7<={BIG_GOAL_TAIL_A7_MAX}）：市场对整条超大球带防范极深，是碾压型大球真信号（实证巴西6-2/大阪6-1被旧单点诱盘误杀）。定档HIGH(4+)，主客对称审计大球带并向上审计4-2/5+尾部；【HIGH档弃精确】不押精确比分，主推大球/大胜方向。")
    elif a4 and a4 <= 5.3:
        qs.append(f"4球赔率偏低(a4={a4})但5球未同步压(a5={a5}, a5/a4>{BIG_GOAL_SLOPE_THRESHOLD})且无超大球尾部共振：疑似单点诱盘，不可仅凭a4低就释放大球。优先审计MID(2-3球)平衡带，除非联赛风格偏大球或资金强推一方。")
    if mode_g in (0, 1, 2):
        qs.append("总进球主模态在0-2球：不能机械输出2-1，必须审计0-0/1-0/0-1/1-1/2-0/0-2。")
    if mode_g in (4, 5, 6, 7):
        qs.append("总进球主模态在4+：不能机械输出1-0/1-1，必须主客对称审计3-1/1-3/2-2/3-2/2-3/4-1/1-4/4-2/胜其他。")
    # ============================================================
    # 世界杯/国际赛比分形状强约束（intl_score_bias_audit_20260610 落地）
    # 数据支撑：X-0 零封预测 73% 失败；同方向比分低估:高估=5:1；判平默认1-1只中3/9。
    # 06-10 实证：奥地利无意走对路径(3-1命中)，挪威踩零封幻觉(0-3→实际1-4)。
    # 此三条只挂 world_cup/intl_friendly，不污染俱乐部联赛读盘。
    # ============================================================
    _lg = str(match_obj.get("league", ""))
    _is_intl = any(t in _lg for t in ["世界杯", "world cup", "worldcup", "fifa world", "国际赛", "国际友谊", "友谊赛", "热身赛", "friendly"])
    if _is_intl:
        qs.append("【零封税·条件化】国际赛/世界杯不能机械默认 X-0，也不能机械给负方安慰球。若弱方有独立破门证据（反击/xG/定位球/对手防线轮换/BTTS盘口共振），优先保留 X-1；若强弱悬殊、弱方破门证据不足且零封比分簇(2-0/3-0/4-0)低赔集中，必须允许并优先审计 N-0，不得因旧零封税强行上修 N-1。")
        qs.append("【进球带上修·条件化】国际赛/世界杯方向判定不变，但进球带上修只在总进球曲线整簇塌缩或强队火力证据充分时使用；深盘造强但胜赔不实压、1-1锚点未抬死、弱队可能极限收缩时，必须把0-0/1-1列入最终候选并说明为什么没有入选。")
        qs.append("【判平二段裁决】若最终判平局，禁止默认 1-1，必须在 0-0/1-1/2-2 三者间用进球曲线分位(a0/a2/a4)显式选形状并写出理由。数据支撑：9 场判平全押 1-1 仅中 3。")
        qs.append("【世界杯淘汰赛硬审计】小组赛已结束；当前世界杯默认按淘汰赛90分钟审计。必须显式回答：①90分钟平局/加时/点球风险是否被盘口低估；②强队是否存在慢热、领先后降速或保守控局；③弱队是否具备低位铁桶、反击、定位球、门将超常发挥的爆冷路径；④主力首发/伤停/停赛是否支持热门穿盘；⑤正确比分簇是否真正支持净胜≥2，而不是只支持窄胜。")
        qs.append("【淘汰赛比分簇优先级】淘汰赛不是机械小球，但容错率低。必须优先比较 0-0/1-1/1-0/0-1/2-1/1-2/2-0/0-2；若要释放 3-1/1-3/2-2/3-2/2-3/4-1/1-4，必须有总进球曲线整簇塌缩、BTTS/xG/战术开放或盘口强保护的硬证据。")
        qs.append("【热门穿盘约束】淘汰赛强弱悬殊也不能默认大胜。若最终选择热门净胜≥2，必须说明为什么 1-0/2-0/2-1/1-1/0-0/拖入加时路径被排除；缺少外部首发伤停与低水市场确认时，推荐等级不得高于 B。")
        # [补丁A 2026-06-22] 单边碾压上修先验(市场版,不依赖pred)：深盘+某方零封簇低赔=单边碾压结构,
        # 第一轮21球缺口集中在此类8场。与曲线塌缩判据互补(碾压场总进球分布天然分散,a4常>5.3不触发)。
        try:
            _ub_line = _parse_handicap_value(match_obj.get("give_ball", match_obj.get("handicap", match_obj.get("rq", ""))))
            if _ub_line is not None and abs(_ub_line) >= 1.5:
                _h_cs = min([o for o in [get_market_odds_for_score(match_obj, s) for s in ("2-0", "3-0")] if o] or [99])
                _a_cs = min([o for o in [get_market_odds_for_score(match_obj, s) for s in ("0-2", "0-3")] if o] or [99])
                _fav, _cs_low = ("home", _h_cs) if _h_cs <= _a_cs else ("away", _a_cs)
                if _cs_low <= 6.0:
                    _up = "3-0/3-1/4-1" if _fav == "home" else "0-3/1-3/1-4"
                    qs.append(f"【单边碾压进球上修·谨慎】本场深盘(让球{abs(_ub_line):.2f})且{'主' if _fav=='home' else '客'}方零封簇低赔({_cs_low:.2f})=单边优势结构。淘汰赛阶段只能把进球带从2-0/2-1上修审计到{_up}作为候选，不得机械强制大胜；若最终主推高比分，必须同时排除1-0/2-0/1-1/加时路径，并说明总进球曲线或盘口为何支持突破保守土壤。")
        except Exception:
            pass
    tpl = hand_f.get("score_shape_template", {})
    must = tpl.get("must_audit_scores", [])
    if must:
        qs.append(f"让球盘形态模板要求重点比较：{','.join(must)}。AI必须说明最终比分如何从这些候选中胜出。")
    if not qs:
        qs.append("必须同时比较：正确比分低赔簇、总进球最低赔、让球盘形态、联赛/球队风格，禁止默认1-1或2-1。")
    return qs


def _base_evidence_packet(match_obj: Dict[str, Any], index: int) -> Dict[str, Any]:
    m = _strip_output_fields(match_obj)
    style_keys = [
        "league_style", "league_profile", "team_style", "home_style", "away_style", "play_style",
        "tactical_style", "pace_rating", "tempo", "home_form", "away_form", "weather", "injury",
        "lineup", "news", "motivation", "schedule", "home_rank", "away_rank", "home_stats", "away_stats",
    ]
    correct_score_odds = {sc: m.get(key) for sc, key in CRS_FULL_MAP.items() if m.get(key) not in (None, "", 0, "0")}
    total_goals_odds = {str(i): m.get(f"a{i}") for i in range(8) if m.get(f"a{i}") not in (None, "", 0, "0")}
    score_anchor = _score_anchor_facts(m)
    total_anchor = _total_goal_anchor_facts(m)
    handicap_anchor = _handicap_anchor_facts(m)
    league_anchor = _league_style_anchor_facts(m)
    cross_questions = _cross_anchor_questions(m)
    evidence = {
        "match": index,
        "identity": {
            "home_team": m.get("home_team", m.get("home", "Home")),
            "away_team": m.get("away_team", m.get("guest", "Away")),
            "league": m.get("league", m.get("cup", "")),
            "match_num": m.get("match_num", ""),
            "match_time": m.get("match_time", m.get("time", "")),
            "match_id": m.get("match_id", m.get("fixture_id")),
            "kickoff_at": m.get("kickoff_at"),
            "captured_at": m.get("captured_at"),
        },
        "lottery_market_1x2": {"home": m.get("sp_home", m.get("win")), "draw": m.get("sp_draw", m.get("same")), "away": m.get("sp_away", m.get("lose")), "note": "中国体彩竞彩抓包赔率，不是欧洲均赔。"},
        "handicap": {"raw": m.get("give_ball", m.get("handicap", m.get("rq", "")))},
        "movement": {"change": m.get("change", {}), "change_is_direction_code": bool(m.get("change_is_direction_code", False)), "coding_note": "change_is_direction_code=true 时，-1=降水/下降，0=不变，1=升水/上升。", "odds_movement": m.get("odds_movement", {})},
        "public_vote": m.get("vote", {}),
        "total_goals_odds": total_goals_odds,
        "correct_score_odds": correct_score_odds,
        "half_full_time_odds": {HFTF_MAP[k]: m.get(k) for k in HFTF_MAP if m.get(k) not in (None, "", 0, "0")},
        "derived_market_facts_no_judgement": {"score_market_facts": _score_market_facts(m), "total_goal_market_facts": _total_goal_market_facts(m), "half_full_market_facts": _half_full_facts(m)},
        "ai_anchor_facts_no_judgement": {
            "score_anchor_facts": score_anchor,
            "total_goal_anchor_facts": total_anchor,
            "handicap_anchor_facts": handicap_anchor,
            "league_style_anchor_facts": league_anchor,
            "mandatory_cross_anchor_questions": cross_questions,
            "important_note": "以上锚点只作为 AI 审计任务与市场事实，不是本地预测。AI 必须自己判断这些锚点是否成立，并在 anchor_audit 中逐项回答。",
        },
        "context_raw_fields": {
            "information": m.get("information", ""), "points": m.get("points", ""), "baseface": m.get("baseface", ""),
            "expert_intro": m.get("expert_intro", ""), "intelligence": m.get("intelligence", ""),
            "style_and_team_core": {k: m.get(k) for k in style_keys if m.get(k) not in (None, "", {}, [])},
        },
        "data_quality": {
            "has_1x2": all(m.get(k) not in (None, "", 0, "0") for k in ["sp_home", "sp_draw", "sp_away"]),
            "has_total_goals": bool(total_goals_odds),
            "has_correct_score": bool(correct_score_odds),
            "has_vote": isinstance(m.get("vote"), dict) and bool(m.get("vote")),
            "has_change": isinstance(m.get("change"), dict) and bool(m.get("change")),
            "has_context_news": any(_exists(m.get(k)) for k in ["information", "points", "injury", "lineup", "news"]),
            "team_stats_reliable": all(
                isinstance(m.get(k), dict) and bool(m[k])
                and m[k].get("data_available") is True
                and not m[k].get("estimated", False)
                for k in ("home_stats", "away_stats")
            ),
        },
    }

    if evidence["data_quality"]["has_1x2"]:
        h = _f(m.get("sp_home"))
        d = _f(m.get("sp_draw"))
        a = _f(m.get("sp_away"))
        if h > 0 and d > 0 and a > 0:
            raw_h = 1 / h
            raw_d = 1 / d
            raw_a = 1 / a
            sum_raw = raw_h + raw_d + raw_a

            fair_h = raw_h / sum_raw
            fair_d = raw_d / sum_raw
            fair_a = raw_a / sum_raw

            evidence["market_implied"] = {
                "home_raw_prob": round(raw_h, 4),
                "draw_raw_prob": round(raw_d, 4),
                "away_raw_prob": round(raw_a, 4),
                "overround": round(sum_raw - 1, 4),
                "home_fair_prob": round(fair_h, 4),
                "draw_fair_prob": round(fair_d, 4),
                "away_fair_prob": round(fair_a, 4),
                "home_fair_odds": round(1 / fair_h, 4),
                "draw_fair_odds": round(1 / fair_d, 4),
                "away_fair_odds": round(1 / fair_a, 4)
            }

    return evidence


def _safe_pct_from_odds(odds: float) -> float:
    return 100.0 / odds if odds and odds > 1.0001 else 0.0


def _shin_devig_3way(odds: Dict[str, Any], max_iter: int = 1000, tol: float = 1e-12) -> Tuple[Dict[str, float], float]:
    """
    基于 Jullien & Salanié (1994) 论文的 Shin Method 不动点迭代实现。
    精准剥离庄家抽水并求解 insider trading 暴露指数 z-value。
    """
    raw_odds = {k: _f(v, 0.0) for k, v in odds.items()}
    if any(v <= 1.01 for v in raw_odds.values()):
        return {k: 33.33 for k in odds}, 0.0

    pi = {k: 1.0 / v for k, v in raw_odds.items()}
    sum_pi = sum(pi.values())
    n = len(odds)

    zz_prev = 0.0
    zz_tmp = 0.0
    for _ in range(max_iter):
        zz_prev = zz_tmp
        s_terms = sum(math.sqrt(zz_prev**2 + 4.0 * (1.0 - zz_prev) * ((val**2) / sum_pi)) for val in pi.values())
        zz_tmp = (s_terms - 2.0) / (n - 2) if n > 2 else 0.0
        if abs(zz_tmp - zz_prev) <= tol:
            break

    z = zz_tmp
    probs = {}
    denom = 2 * (1.0 - z) if z < 1.0 else 1.0
    for k, p_val in pi.items():
        if z >= 1.0:
            probs[k] = 0.0
        else:
            term = z**2 + 4.0 * (1.0 - z) * ((p_val**2) / sum_pi)
            probs[k] = (math.sqrt(term) - z) / denom

    s_probs = sum(probs.values())
    if s_probs > 0:
        fair_probs = {k: round(v / s_probs * 100.0, 3) for k, v in probs.items()}
    else:
        fair_probs = {k: round(100.0 / n, 3) for k in odds}

    return fair_probs, round(z, 5)


def _devig_3way(odds: Dict[str, Any]) -> Dict[str, float]:
    fair, _ = _shin_devig_3way(odds)
    return fair


def _rank_rows_by_odds(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = sorted([r for r in rows if _f(r.get("odds"), 0) > 1.01], key=lambda r: _f(r.get("odds"), 9999))
    for n, r in enumerate(out, 1):
        r["rank"] = n
    return out


def _movement_label(code: Any) -> str:
    """竞彩抓包常见 change 方向码：-1=赔率下降/压低，0=无变化，1=赔率上升/抬高。"""
    c = _i(code, 99)
    if c == -1:
        return "odds_down_market_support_up"
    if c == 1:
        return "odds_up_market_support_down"
    if c == 0:
        return "unchanged"
    return "unknown"


def normalize_match_v203(raw_m: Dict[str, Any]) -> Dict[str, Any]:
    m = dict(raw_m or {})
    home = m.get("home_team") or m.get("home") or m.get("host") or m.get("team_home") or m.get("homeName") or "Home"
    away = m.get("away_team") or m.get("guest") or m.get("away") or m.get("team_away") or m.get("awayName") or "Away"
    m["home_team"] = home
    m["away_team"] = away
    m["home"] = home
    m["guest"] = away

    # 竞彩 1X2
    m["sp_home"] = m.get("sp_home", m.get("win"))
    m["sp_draw"] = m.get("sp_draw", m.get("same"))
    m["sp_away"] = m.get("sp_away", m.get("lose"))

    # 原代码常把 [] 当 dict 处理，这里统一包一层 safe dict。
    for k in ["change", "hhad_change", "ttg_change", "crs_change", "hafu_change", "vote"]:
        if not isinstance(m.get(k), dict):
            m[k] = {}
    return m


def compile_1x2_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    odds = {"home": m.get("sp_home", m.get("win")), "draw": m.get("sp_draw", m.get("same")), "away": m.get("sp_away", m.get("lose"))}
    rows = _rank_rows_by_odds([{"direction": k, "odds": _f(v, 0.0)} for k, v in odds.items()])

    # 采用高精度 Shin Method 剥离 1X2 抽水并求出 z-value
    fair, z_val = _shin_devig_3way(odds)

    return {
        "available": all(_f(v, 0.0) > 1.01 for v in odds.values()),
        "odds": odds,
        "fair_no_margin_pct": fair,
        "insider_trading_z_index": z_val, # 物理注入 z-value 事实
        "lowest_direction": rows[0]["direction"] if rows else "unknown",
        "ranked": rows,
        "market_gap": {
            "home_vs_away_odds_ratio": round(_f(odds.get("away"), 0.0) / max(_f(odds.get("home"), 0.0), 1e-9), 3) if _f(odds.get("home"), 0.0) else None,
            "favorite_fair_pct": max(fair.values()) if fair else 0.0,
        },
    }


def compile_hhad_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    rq = _f(m.get("give_ball", m.get("handicap", m.get("rq", 0))), 0.0)
    odds = {
        "hhad_win": _f(m.get("hhad_win"), 0.0),
        "hhad_same": _f(m.get("hhad_same"), 0.0),
        "hhad_lose": _f(m.get("hhad_lose"), 0.0),
    }
    rows = _rank_rows_by_odds([{"code": k, "odds": v} for k, v in odds.items()])
    fair = _devig_3way(odds)

    # 竞彩让球语义。rq=-1 表示主让1；rq=+1 表示主受让1。
    if rq < 0:
        n = abs(int(rq)) if float(rq).is_integer() else abs(rq)
        semantic = {
            "hhad_win": f"home_cover_win_by_more_than_{n}",
            "hhad_same": f"home_exact_win_by_{n}",
            "hhad_lose": f"home_no_cover_draw_or_away_or_win_by_less_than_{n}",
        }
    elif rq > 0:
        n = int(rq) if float(rq).is_integer() else rq
        semantic = {
            "hhad_win": f"home_plus_{n}_wins_home_win_or_draw_or_lose_by_less_than_{n}",
            "hhad_same": f"home_exact_lose_by_{n}",
            "hhad_lose": f"home_plus_{n}_loses_by_more_than_{n}",
        }
    else:
        semantic = {"hhad_win": "home_win", "hhad_same": "draw", "hhad_lose": "away_win"}

    return {
        "available": all(v > 1.01 for v in odds.values()),
        "rq": rq,
        "odds": odds,
        "fair_no_margin_pct": fair,
        "ranked": rows,
        "lowest_hhad_code": rows[0]["code"] if rows else "unknown",
        "semantic_map": semantic,
        "interpretation_rule": "事实映射，不代表本地推荐。Gemini 必须结合 1X2/CRS/TTG 审计让球是否支持穿盘、赢一球或不胜。",
    }


def compile_ttg_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for i in range(8):
        odd = _f(m.get(f"a{i}"), 0.0)
        if odd > 1.01:
            rows.append({"goals": i, "odds": odd, "change_code": _as_dict(m.get("ttg_change")).get(f"a{i}"), "change_label": _movement_label(_as_dict(m.get("ttg_change")).get(f"a{i}"))})
    rows = _rank_rows_by_odds(rows)
    # goal-band pressure by implied odds, not a prediction.
    band_map = {"0-1": [0, 1], "2": [2], "3": [3], "4+": [4, 5, 6, 7]}
    band_pressure = []
    for band, goals in band_map.items():
        vals = [r for r in rows if r["goals"] in goals]
        implied_sum = sum(_safe_pct_from_odds(_f(r.get("odds"), 0.0)) for r in vals)
        min_odd = min([_f(r.get("odds"), 9999) for r in vals], default=0.0)
        band_pressure.append({"goal_band": band, "goals": goals, "min_odds": round(min_odd, 3), "raw_implied_sum": round(implied_sum, 3)})
    band_pressure.sort(key=lambda r: (-r["raw_implied_sum"], r["min_odds"] if r["min_odds"] else 9999))
    return {
        "available": bool(rows),
        "lowest_total_goals": rows[:8],
        "mode_goals": rows[0]["goals"] if rows else None,
        "goal_band_pressure": band_pressure,
        "movement_summary": [r for r in rows if r.get("change_label") not in ("unknown", "unchanged")],
    }


def compile_hftf_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for code, label in HFTF_MAP.items():
        odd = _f(m.get(code), 0.0)
        if odd > 1.01:
            rows.append({"code": code, "label": label, "odds": odd, "change_code": _as_dict(m.get("hafu_change")).get(code), "change_label": _movement_label(_as_dict(m.get("hafu_change")).get(code))})
    rows = _rank_rows_by_odds(rows)
    return {"available": bool(rows), "lowest": rows[:9], "movement_summary": [r for r in rows if r.get("change_label") not in ("unknown", "unchanged")]}


def compile_crs_rows(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    chg = _as_dict(m.get("crs_change"))
    rows = []
    for score, key in CRS_FULL_MAP.items():
        odd = _f(m.get(key), 0.0)
        if odd > 1.01:
            rows.append({
                "score": score,
                "key": key,
                "odds": odd,
                "direction": _score_direction(score),
                "total_goals": _score_total(score),
                "goal_band": _score_goal_band(score),
                "btts": _score_btts(score),
                "change_code": chg.get(key),
                "change_label": _movement_label(chg.get(key)),
            })
    rows = _rank_rows_by_odds(rows)
    # direction ranks
    by_dir = {"home": [], "draw": [], "away": []}
    for r in rows:
        by_dir.setdefault(r.get("direction"), []).append(r)
    for arr in by_dir.values():
        for n, r in enumerate(arr, 1):
            r["direction_rank"] = n
    return rows


SCORE_CLUSTERS = {
    "low_score_draw_cluster": ["0-0", "1-1", "1-0", "0-1"],
    "home_narrow_win_cluster": ["1-0", "2-0", "2-1"],
    "away_narrow_win_cluster": ["0-1", "0-2", "1-2"],
    "high_btts_tail_cluster": ["2-2", "3-1", "1-3", "3-2", "2-3"],
    "home_cover_cluster": ["2-0", "3-0", "3-1", "4-0", "4-1"],
    "away_cover_cluster": ["0-2", "0-3", "1-3", "0-4", "1-4"],
}


BIG_GOAL_CLUSTER = ["3-1", "1-3", "2-2", "3-2", "2-3", "4-1", "1-4", "4-2", "2-4", "4-0", "0-4"]


BIG_GOAL_CLUSTER_STR = "/".join(BIG_GOAL_CLUSTER)


BIG_GOAL_PRIMARY = ["3-1", "1-3", "2-2", "3-2", "2-3", "4-1", "1-4", "4-2", "2-4"]


BIG_GOAL_PRIMARY_STR = "/".join(BIG_GOAL_PRIMARY)


ADJACENT_AUDIT_MAP = {
    "2-1": ["1-1", "1-0", "2-0", "1-2", "2-2", "3-1", "4-1"],
    "1-2": ["1-1", "0-1", "0-2", "2-1", "2-2", "1-3", "1-4"],
    "2-0": ["1-0", "3-0", "2-1", "0-0", "1-1", "3-1"],
    "0-2": ["0-1", "0-3", "1-2", "0-0", "1-1", "1-3"],
    "1-0": ["0-0", "1-1", "2-0", "2-1", "0-1"],
    "0-1": ["0-0", "1-1", "0-2", "1-2", "1-0"],
    "1-1": ["0-0", "1-0", "0-1", "2-1", "1-2", "2-2", "3-1", "1-3"],
    "3-1": ["2-1", "2-0", "3-0", "2-2", "4-1", "3-2", "4-2"],
    "1-3": ["1-2", "0-2", "0-3", "2-2", "1-4", "2-3", "2-4"],
    "2-2": ["2-1", "1-2", "3-1", "1-3", "3-2", "2-3", "3-3"],
    "3-2": ["2-2", "3-1", "2-3", "4-2", "2-1", "4-1"],
    "2-3": ["2-2", "1-3", "3-2", "2-4", "1-2", "1-4"],
    "4-1": ["3-1", "3-0", "4-0", "4-2", "2-1", "3-2"],
    "1-4": ["1-3", "0-3", "0-4", "2-4", "1-2", "2-3"],
    "3-0": ["2-0", "3-1", "4-0", "2-1", "4-1"],
    "0-3": ["0-2", "1-3", "0-4", "1-2", "1-4"],
}


def compile_score_cluster_diagnostics(m: Dict[str, Any]) -> Dict[str, Any]:
    rows = compile_crs_rows(m)
    odds_by_score = {r["score"]: _f(r["odds"], 0.0) for r in rows}

    clusters = []
    for name, scores in SCORE_CLUSTERS.items():
        present = [s for s in scores if s in odds_by_score]
        implied_sum = sum(_safe_pct_from_odds(odds_by_score[s]) for s in present)
        min_odd = min([odds_by_score[s] for s in present], default=0.0)
        mean_odd = sum([odds_by_score[s] for s in present]) / max(len(present), 1) if present else 0.0
        lowest_scores = sorted([{"score": s, "odds": odds_by_score[s]} for s in present], key=lambda x: x["odds"])[:4]
        clusters.append({
            "cluster": name,
            "scores": present,
            "min_odds": round(min_odd, 3),
            "mean_odds": round(mean_odd, 3),
            "raw_implied_sum": round(implied_sum, 3),
            "lowest_scores": lowest_scores,
        })
    clusters.sort(key=lambda r: (-r["raw_implied_sum"], r["min_odds"] if r["min_odds"] else 9999))

    adjacent = {}
    for base, rivals in ADJACENT_AUDIT_MAP.items():
        if base not in odds_by_score:
            continue
        base_odd = odds_by_score[base]
        rival_rows = []
        for rv in rivals:
            if rv not in odds_by_score:
                continue
            rv_odd = odds_by_score[rv]
            rival_rows.append({
                "rival": rv,
                "rival_odds": rv_odd,
                "lower_than_base": rv_odd < base_odd,
                "near_base": abs(rv_odd - base_odd) / max(base_odd, 1e-9) <= 0.18,
            })
        adjacent[base] = {"base_odds": base_odd, "rivals": sorted(rival_rows, key=lambda x: x["rival_odds"])}

    by_dir = {"home": [], "draw": [], "away": []}
    for r in rows:
        by_dir[r["direction"]].append(r)

    return {
        "available": bool(rows),
        "lowest_scores_overall": rows[:12],
        "lowest_scores_by_direction": {d: arr[:6] for d, arr in by_dir.items()},
        "cluster_ranking": clusters,
        "adjacent_score_audit_table": adjacent,
        "movement_summary": [r for r in rows if r.get("change_label") not in ("unknown", "unchanged")],
        "required_gemini_rule": "Gemini 输出 predicted_score 前必须先读取 adjacent_score_audit_table；若 rival_odds 更低或接近但不选，必须解释。解释不足时 recommendation.tier 最高 B。",
    }


def compile_public_vote_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    vote = _as_dict(m.get("vote"))
    three = {"home": _f(vote.get("win"), 0.0), "draw": _f(vote.get("same"), 0.0), "away": _f(vote.get("lose"), 0.0)}
    hhad = {"hhad_win": _f(vote.get("hhad_win"), 0.0), "hhad_same": _f(vote.get("hhad_same"), 0.0), "hhad_lose": _f(vote.get("hhad_lose"), 0.0)}
    dom = max(three.items(), key=lambda kv: kv[1])[0] if any(three.values()) else "unknown"
    return {
        "available": bool(vote),
        "vote_pct_1x2": three,
        "dominant_public_1x2": dom,
        "public_skew_strength": max(three.values()) if any(three.values()) else 0.0,
        "vote_pct_hhad": hhad,
    }


def compile_sharp_money_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    one = compile_1x2_facts(m)
    hhad = compile_hhad_facts(m)
    vote = compile_public_vote_facts(m)
    ttg = compile_ttg_facts(m)
    crs_diag = compile_score_cluster_diagnostics(m)

    warnings: List[str] = []
    candidates: List[Dict[str, Any]] = []

    public_side = vote.get("dominant_public_1x2", "unknown")
    public_strength = _f(vote.get("public_skew_strength"), 0.0)
    market_side = one.get("lowest_direction", "unknown")

    # 只有 1X2 change 缺失时，不准声称真实 RLM。只能标记 public-vs-market contradiction。
    had_change = _as_dict(m.get("change"))
    if not had_change:
        warnings.append("had_change_missing_cannot_confirm_true_rlm")

    if public_side in VALID_DIRS and market_side in VALID_DIRS:
        if public_strength >= 58 and public_side != market_side:
            candidates.append({
                "side": market_side,
                "reason": "public_vote_dominant_but_1x2_lowest_market_on_other_side",
                "strength": "medium" if public_strength >= 65 else "weak",
                "public_side": public_side,
                "market_side": market_side,
            })

    # CRS 降赔项：-1 是压低，说明该比分市场支持上升。
    crs_down = [r for r in crs_diag.get("movement_summary", []) if r.get("change_label") == "odds_down_market_support_up"]
    for r in crs_down[:8]:
        candidates.append({
            "side": r.get("direction"),
            "reason": f"crs_score_odds_down:{r.get('score')}",
            "strength": "medium" if r.get("rank", 99) <= 8 else "weak",
            "score": r.get("score"),
            "odds": r.get("odds"),
        })

    # TTG 降赔：只说明总进球形态支持增强。
    ttg_down = [r for r in ttg.get("movement_summary", []) if r.get("change_label") == "odds_down_market_support_up"]
    goal_shape_candidates = [{"goals": r.get("goals"), "odds": r.get("odds"), "reason": "ttg_odds_down"} for r in ttg_down[:5]]

    # HHAD 最低项可作为穿盘/不穿盘事实，但不是方向裁决。
    hhad_low = hhad.get("lowest_hhad_code", "unknown")
    if hhad_low != "unknown":
        candidates.append({
            "side": "handicap_structure",
            "reason": f"lowest_hhad={hhad_low}:{hhad.get('semantic_map', {}).get(hhad_low, '')}",
            "strength": "medium",
            "hhad_lowest_code": hhad_low,
        })

    strong_count = sum(1 for c in candidates if c.get("strength") == "medium")
    confidence = "strong" if strong_count >= 3 else "medium" if strong_count >= 1 else "weak"

    return {
        "public_side": public_side,
        "public_strength": public_strength,
        "market_lowest_side": market_side,
        "reverse_line_movement": {
            "detected": False if not had_change else None,
            "status": "unavailable_without_had_change" if not had_change else "requires_open_current_odds",
            "note": "当前抓包大多只有 change 方向码或空数组；没有开盘/即时赔率序列时不能硬判真实 RLM。",
        },
        "sharp_side_candidates": candidates[:12],
        "goal_shape_candidates": goal_shape_candidates,
        "confidence": confidence,
        "warnings": warnings,
        "hard_rule_for_ai": "AI 可以使用 sharp_side_candidates 作为资金/市场异动事实，但不得把 warnings 缺失的数据当成已确认聪明钱。",
    }


def compile_packet_context_facts(m: Dict[str, Any]) -> Dict[str, Any]:
    analyse = _as_dict(m.get("analyse"))
    information = _as_dict(m.get("information"))
    points = _as_dict(m.get("points"))

    injury = {
        "home_injury": information.get("home_injury", ""),
        "guest_injury": information.get("guest_injury", ""),
    }
    news_blocks = {
        "intro": m.get("intro", ""),
        "analyse_intro": analyse.get("intro", ""),
        "analyse_baseface": analyse.get("baseface", ""),
        "information_home_good": information.get("home_good_news", ""),
        "information_guest_good": information.get("guest_good_news", ""),
        "information_home_bad": information.get("home_bad_news", ""),
        "information_guest_bad": information.get("guest_bad_news", ""),
        "points_deep": points.get("deep", ""),
        "points_match_points": points.get("match_points", ""),
    }
    nonempty_news = {k: v for k, v in news_blocks.items() if _exists(v)}

    third_party_picks = {
        "predict_array": _as_list(m.get("predict")),
        "analyse_had": analyse.get("had_analyse", []),
        "analyse_ttg": analyse.get("ttg_analyse", []),
        "analyse_hafu": analyse.get("hafu_analyse", []),
        "analyse_crs": analyse.get("crs_analyse", []),
        "analyse_odds_refs": {
            "had_odds": analyse.get("had_odds", ""),
            "ttg_odds": analyse.get("ttg_odds", ""),
            "hafu_odds": analyse.get("hafu_odds", ""),
            "crs_odds": analyse.get("crs_odds", ""),
        }
    }

    return {
        "available": bool(nonempty_news or injury or third_party_picks.get("predict_array")),
        "packet_news_blocks": nonempty_news,
        "injury_blocks": injury,
        "team_lists": {
            "home_first_team": information.get("home_first_team", ""),
            "guest_first_team": information.get("guest_first_team", ""),
        },
        "third_party_packet_picks": third_party_picks,
        "source_reliability_note": "这些是抓包内置情报/推荐，不等于实时外部 Web sources。若 AI_NATIVE_WEB=false 或 no_web_tool_available，不能把它们包装成联网来源。",
    }


def compile_league_volatility_profile(m: Dict[str, Any]) -> Dict[str, Any]:
    league = str(m.get("cup", m.get("league", "")))
    high_goal = any(x in league for x in ["德甲", "德乙", "荷甲", "挪超", "瑞典", "美职", "澳超"])
    low_goal = any(x in league for x in ["意甲", "西甲", "法甲", "芬超", "日职", "韩职"])
    drawish = any(x in league for x in ["法甲", "西甲", "意甲", "芬超", "韩职", "日职"])
    return {
        "league": league,
        "goal_volatility": "high" if high_goal else "low" if low_goal else "medium",
        "draw_baseline": "high" if drawish else "medium",
        "tail_risk": "high" if high_goal else "medium",
        "note": "联赛 profile 只作为 Gemini 风险审计提醒；不能直接覆盖 AI 比分。",
    }


def build_enhanced_market_modules(match_obj: Dict[str, Any], index: int) -> Dict[str, Any]:
    m = normalize_match_v203(match_obj)
    return {
        "market_microstructure_v203": {
            "one_x_two": compile_1x2_facts(m),
            "handicap_hhad": compile_hhad_facts(m),
            "total_goals_ttg": compile_ttg_facts(m),
            "half_full_time": compile_hftf_facts(m),
        },
        "score_cluster_diagnostics_v203": compile_score_cluster_diagnostics(m),
        "sharp_money_facts_v203": compile_sharp_money_facts(m),
        "packet_context_facts_v203": compile_packet_context_facts(m),
        "league_volatility_profile_v203": compile_league_volatility_profile(m),
    }


def build_evidence_packet(match_obj: Dict[str, Any], index: int) -> Dict[str, Any]:
    """
    v20.6.0 升级版 Evidence Compiler — 融入本地量化影子事实与竞彩风控背离监测。
    【核心改动】：
    1. 整合本地 5 个闲置量化模块（战意、经验、泊松、蒸汽聪明钱），在编译事实阶段提前测算。
    2. 计算中国竞彩特有的 Overround（超额抽水）与区域风控倾斜。
    3. 将静态数理估值与本地经验结果作为 AI 事实参考，但从 prompt 协议上释放“AI 必须屈从数理”的过度施压，
       改而要求 AI 主动探测“数理估值（静态）与真实市场（变盘/诱盘/热度 skew）”之间的背离（Divergence），
       以此戳破庄家做盘陷阱，实现真正的逆向博弈思维。
    """
    engine = prediction_engine()
    if engine.AI_RUN_MODE == "panel":
        try:
            from .score_policy import build_evidence
        except ImportError:
            from score_policy import build_evidence
        return build_evidence(engine, match_obj, index)
    evidence = _base_evidence_packet(match_obj, index)
    try:
        # 1. 引入本地量化与基本面组件
        import league_intel
        import experience_rules
        from league_context import build_league_context

        league_key = league_intel.detect_league_key(match_obj.get("league", ""))

        # 战意基本面挖掘
        motivation_facts = league_intel.analyze_motivation(match_obj, league_key)

        evidence["league_context"] = build_league_context(match_obj)
        world_cup_reading = (league_intel.analyze_world_cup_context(match_obj)
                             if engine.AI_RUN_MODE not in {"single_pass", "panel"} else None)


        # 经验规则引擎
        prediction_shell = {"home_win_pct": 33, "draw_pct": 33, "away_win_pct": 34, "model_consensus": 2}
        experience_verdict = experience_rules.apply_experience_to_prediction(match_obj, prediction_shell)

        # v20.7 P0 去污: 移除 SteamMoveDetector 伪 steam 旁路。
        # 实证: 竞彩抓包 change 仅为方向码 -1/0/1(967场全样本零浮点增量),
        # SteamMoveDetector 把 -1 当作 -1.00 odds 暴跌, 对几乎每场"赔率下行"比赛喷射
        # 满格 strength=10 伪 steam 信号并注入 AI 终审, 污染读盘且违反"不造假"军规。
        # 方向码事实已由 compile_sharp_money_facts(_movement_label) 这条诚实链单一承担。

        # 2. 计算中国竞彩超额抽水 (Overround) —— 纯市场事实，非数理锚
        overround = 0.0
        has_1x2 = all(match_obj.get(k) not in (None, "", 0, "0") for k in ["sp_home", "sp_draw", "sp_away"])
        if has_1x2:
            try:
                h = float(match_obj.get("sp_home") or 0)
                d = float(match_obj.get("sp_draw") or 0)
                a = float(match_obj.get("sp_away") or 0)
                if h > 0 and d > 0 and a > 0:
                    overround = (1/h + 1/d + 1/a) - 1.0
            except (TypeError, ValueError, ZeroDivisionError):
                pass

        # 3. 注入竞彩超额抽水事实（纯市场事实，不含任何泊松/数理比分锚，避免污染 AI 读盘）
        evidence["jingcai_market_facts"] = {
            "jingcai_overround_pct": round(overround * 100, 2),
            "note": (
                "这是中国体彩竞彩 1X2 的超额抽水率（Overround），由三向赔率隐含概率之和减 1 得到，属客观市场事实。"
                "竞彩抽水通常 11% 左右且有极强区域风控倾向（为规避大众热门会过度降水）。"
                "AI 应将抽水率作为庄家做盘强度的背景参考，结合大众投票/临场变盘/资金流自行读盘探测诱盘陷阱，"
                "系统不提供任何静态数理比分基准，比分与方向判断完全由 AI 像人一样读盘推理得出。"
            )
        }

        # 5. 整合本地量化智能作为原始事实，交给 AI 决策
        evidence["local_quantitative_intelligence"] = {
            "motivation_scenarios": motivation_facts,
            "world_cup_reading_intel": world_cup_reading,
            "empirical_experience_triggered_rules": experience_verdict.get("experience_analysis", {}).get("rules", []),
            "empirical_over_2_5_pct": experience_verdict.get("over_2_5", 50.0),
            "steam_movement_signals": None,  # v20.7 P0 去污: 伪 steam 旁路已移除, 方向码事实归 sharp_money_facts_v203
            "compiler": "v20.7.1_poisson_purged_steam_fakesig_purged_pure_board_reading"
        }

        # 6. 增强原有的市场模块并合并
        evidence.update(build_enhanced_market_modules(match_obj, index))

        # ============================================================
        # 升级：双轨市场背离校准（Dual-Market Divergence Calibration）
        # ============================================================
        # 提取全球基准低抽水欧赔 (如 Pinnacle/Bet365 收盘欧赔，数据源已支持抓取)
        global_odds = {
            "home": match_obj.get("global_home", match_obj.get("b365_h", match_obj.get("pinnacle_h"))),
            "draw": match_obj.get("global_draw", match_obj.get("b365_d", match_obj.get("pinnacle_d"))),
            "away": match_obj.get("global_away", match_obj.get("b365_a", match_obj.get("pinnacle_a")))
        }

        has_global_1x2 = all(_f(global_odds[k]) > 1.01 for k in ["home", "draw", "away"])

        if has_global_1x2 and evidence["data_quality"]["has_1x2"]:
            # 1. 计算国内竞彩的去抽水 Shin 概率
            # 注意:base evidence 的 lottery_market_1x2 结构为 {home,draw,away,note},无 odds 子键,
            # 因此显式抽取三向赔率(含 note 会污染 devig 入参)。
            _lm = evidence.get("lottery_market_1x2", {}) or {}
            local_1x2_odds = {
                "home": _lm.get("home", match_obj.get("sp_home")),
                "draw": _lm.get("draw", match_obj.get("sp_draw")),
                "away": _lm.get("away", match_obj.get("sp_away")),
            }
            local_probs, local_z = _shin_devig_3way(local_1x2_odds)
            # 2. 计算国际低抽水的去抽水 Shin 概率
            global_probs, global_z = _shin_devig_3way(global_odds)

            # 3. 测算偏斜度: Skew = (Local Prob / Global Prob) - 1.0(守护除零)
            def _safe_skew(loc, glob):
                return (loc / glob - 1.0) if glob and glob > 0 else 0.0
            skew_home = _safe_skew(local_probs["home"], global_probs["home"])
            skew_draw = _safe_skew(local_probs["draw"], global_probs["draw"])
            skew_away = _safe_skew(local_probs["away"], global_probs["away"])

            evidence["dual_market_divergence_calibration"] = {
                "available": True,
                "local_shin_probabilities": local_probs,
                "global_shin_probabilities": global_probs,
                "skew_metrics_pct": {
                    "skew_home_pct": round(skew_home * 100, 2),
                    "skew_draw_pct": round(skew_draw * 100, 2),
                    "skew_away_pct": round(skew_away * 100, 2),
                },
                "insider_z_gap": round(local_z - global_z, 5),
                "interpretation": (
                    "skew_pct > 5.0% 且 z_gap 显著正值：代表国内体彩强行低开该方向赔率避险（诱盘/大热风险，赔率无博弈性价比）；"
                    "skew_pct < -5.0% 且 z_gap 显著：代表国内体彩对该方向赔率给出了超额宽裕度（国际清算已破防，国内滞后，属于核心价值洼地）。"
                )
            }
        else:
            evidence["dual_market_divergence_calibration"] = {
                "available": False,
                "note": "缺少国际欧赔基准或体彩赔率，无法计算防守偏斜度。自动退回单轨博弈。"
            }

        evidence["evidence_compiler_version"] = "v20.7.0_poisson_purged_pure_board_reading"
        evidence.setdefault("protocol_notes", []).extend([
            "v20.6: local_quantitative_intelligence 与 jingcai_market_facts（纯抽水事实）已经预先注入；系统不提供静态数理/泊松比分基准。",
            "v20.6: dual_market_divergence_calibration 已注入高精度 Shin 偏斜度与 z-value，AI 必须检测风控背离。",
            "v20.6: 竞彩高抽水及风控背离探测（Divergence Detection）已启用。AI 必须积极识破静态数理与变盘背离之间的庄家陷阱。",
            "v20.6: sharp_money_facts_v203 是事实编译，不是本地判断Sharp真伪。",
            "v20.6: score_cluster_diagnostics_v203 只描述赔率簇 and 相邻比分关系，不替AI选比分。",
            "v20.6: Gemini 必须基于相邻比分审计给出最终 predicted_score 并回答 mandatory_cross_anchor_questions。"
        ])
    except Exception as e:
        evidence.setdefault("data_quality", {})["v207_pre_inject_error"] = str(e)[:300]
    if engine.AI_RUN_MODE in {"single_pass", "panel"}:
        anchors = evidence.get("ai_anchor_facts_no_judgement", {})
        anchors["mandatory_cross_anchor_questions"] = [
            q for q in anchors.get("mandatory_cross_anchor_questions", [])
            if "世界杯" not in str(q)
        ]
        evidence["protocol_notes"] = ["联赛单轮分析：本地只提供证据与风险限制；不预置比赛结果。"]
        evidence.pop("local_quantitative_intelligence", None)
        evidence.setdefault("jingcai_market_facts", {})["note"] = "三向赔率倒数之和减1；不能仅凭抽水断言操盘或资金流。"
        calibration = evidence.get("dual_market_divergence_calibration", {})
        if calibration.get("available"):
            calibration["interpretation"] = "跨市场去水概率差，仅表示报价差异，不证明聪明钱或获利空间。"
            calibration["source"] = match_obj.get("global_odds_provenance", match_obj.get("global_odds_meta", {}))
    return evidence
