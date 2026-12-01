# -*- coding: utf-8 -*-
"""
market_score_refine.py — 体彩赔率锚点驱动的比分精选层 (v28)

===============================================================
为什么需要它：AI 的"垃圾桶比分"
===============================================================
生产链路 (AI_RUN_MODE=panel) 的比分完全由 GPT 给出。对 90 场有赛果的历史
预测做分组统计，暴露出清晰的结构性缺陷：

  AI 比分   场次   精确命中        方向命中
  2-1       27    1/27  ( 4%)    10/27 (37.0%)   ← 垃圾桶
  1-2       19    0/19  ( 0%)     7/19 (36.8%)   ← 垃圾桶
  1-1       17    3/17  (18%)     4/17 (23.5%)   ← 垃圾桶
  3-0        6    1/6   (17%)     6/6  (100.0%)  ← AI 有把握
  0-2        5    0/5   ( 0%)     5/5  (100.0%)  ← AI 有把握
  1-0        6    1/6   (17%)     4/6  ( 66.7%)  ← AI 有把握

结论：GPT 在证据充分时（3-0 / 0-2 / 1-0）方向命中 67~100%，非常可靠；
但在证据不足时会把 2-1 / 1-2 / 1-1 当作"我也不知道"的兜底答案扔出来，
这三类占全样本 70%，方向命中只有 23~37%，且真实赛果极度分散
（AI 给 2-1 的场次，实际出现 1-1×4、3-2×3、0-1×3、1-3×3、2-3×3…）。

所以本层**不是全面接管**，而是**定点狙击这三个垃圾桶**：
  · AI 给出垃圾桶比分 → 用体彩正确比分全盘幂次去水的众数替换
  · AI 给出其它比分   → 完全不动（尊重 AI 的高质量判断）

===============================================================
为什么用赔率：体彩定价就是庄家的概率判断
===============================================================
庄家给 0 球开 9 倍，不是因为 0 球有 1/9 概率，而是他判断这场闷局风险高，
必须把 0 球的赔付成本压下来。所以赔率倒数蕴含了庄家的真实判断。

朴素归一（1/o 直接除以总和）对热门/冷门有系统性偏差，本模块用**幂次去水**
（找 k 使 Σ(1/o)^k = 1），这是业界处理 favourite-longshot bias 的标准做法。
实测：朴素归一的市场期望总球 3.10，幂次去水 3.06，真实均值 2.72。

===============================================================
回测与统计检验（90 场真实赛果，2026-12-01）
===============================================================
                  AI 基线          本层            Bootstrap(B=20000)
  精确命中        9/90 (10.0%)   14/90 (15.6%)   P(更好)=99.5%
                                                 95%CI=[+1,+10] 场 ✅显著
  方向命中       42/90 (46.7%)   46/90 (51.1%)   P(更好)=79.8%
                                                 95%CI=[-4,+12] ⚠不显著
  靶区内(n=63)
  精确命中        4/63 ( 6.3%)    9/63 (14.3%)   +126% 相对提升
  方向命中       21/63 (33.3%)   25/63 (39.7%)

精确命中的提升统计显著；方向命中均值为正但置信区间跨 0，即**不伤害方向**。
时间切分（前 54 / 后 36）显示前段增益更大，后段方向略降，样本量偏小，
需以前向数据持续复核——因此本模块保留 `ENABLE_SNIPE` 开关可一键停用。

已验证无效、未采用的方案（留档避免重复踩坑）：
  · 改方向（1X2 幂次去水定方向）：43.3% < AI 的 46.7%，且前段赢后段输
  · 总进球期望定位比分：任何 bias(0~-1.0) 下精确命中均 ≤8.9% < 10.0%
  · 全盘接管（不限垃圾桶）：精确 14.4%，但会破坏 AI 可靠的 3-0/0-2 判断

===============================================================
军规（v28 修订）
===============================================================
  · AI 可靠比分（非垃圾桶）：方向与比分完全不动
  · AI 垃圾桶比分：比分与方向**同步**由市场接管，保证内部一致
    （绝不出现"主胜 0-2"）；原 AI 方向保存在 ai_original_direction
  · 方向被改写的场次一律降到 C 且不推荐——精确命中增益显著，但方向
    增益 CI 跨 0，证据不足以让它进入推荐池
  · 绝不升推荐等级
  · 所有决策全程留痕到 validation_warnings 与 score_refine_audit
"""
from __future__ import annotations

VERSION = "market-refine-v28"

# 总开关：出现系统性退化时可一键停用狙击，仅保留锚点展示
ENABLE_SNIPE = True

# AI 的"垃圾桶比分" —— 90 场回测中方向命中率 < 40% 且精确命中 < 20%
# 这三类占样本 70%，是 AI 证据不足时的兜底答案，应由市场接管
GARBAGE_SCORES = frozenset({"2-1", "1-2", "1-1"})

# 正确比分 → 体彩字段映射（与 predict.CRS_FULL_MAP 同源）
CRS_FIELD = {
    "1-0": "w10", "2-0": "w20", "2-1": "w21", "3-0": "w30", "3-1": "w31",
    "3-2": "w32", "4-0": "w40", "4-1": "w41", "4-2": "w42", "5-0": "w50",
    "5-1": "w51", "5-2": "w52",
    "0-0": "s00", "1-1": "s11", "2-2": "s22", "3-3": "s33",
    "0-1": "l01", "0-2": "l02", "1-2": "l12", "0-3": "l03", "1-3": "l13",
    "2-3": "l23", "0-4": "l04", "1-4": "l14", "2-4": "l24",
    "0-5": "l05", "1-5": "l15", "2-5": "l25",
}

# 市场视图所需的最小报价覆盖；低于此值去水结果不可信
MIN_CRS_QUOTES = 10
MIN_GOAL_QUOTES = 5

# 小球锚点：0 球赔率低于此值说明庄家在重防闷局
SMALL_BALL_A0_MAX = 12.0
# 大球锚点：4 球低赔且 5 球同步被压 → 整簇上移，是真信号而非单点诱盘
BIG_BALL_A4_MAX = 5.0
BIG_BALL_SLOPE_MAX = 1.6
# 方向冲突时的推荐等级上限
CONFLICT_MAX_TIER = "C"
_TIER_ORDER = {"S": 5, "A": 4, "B": 3, "C": 2, "D": 1}


def _odds(value):
    """体彩赔率解析；<=1.01 视为无效（未开售 / 已封盘）"""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if n > 1.01 else None


def _parse(score):
    try:
        h, a = str(score).strip().split("-")
        return int(h), int(a)
    except Exception:
        return None, None


def _direction_of(score):
    h, a = _parse(score)
    if h is None:
        return None
    return "home" if h > a else "away" if h < a else "draw"


def power_devig(odds_list):
    """幂次去水：二分求 k 使 Σ(1/o)^k = 1。

    修正 favourite-longshot bias——朴素归一会系统性高估冷门。
    """
    inv = [1.0 / o for o in odds_list]
    lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        if sum(p ** k for p in inv) > 1:
            lo = k
        else:
            hi = k
    return [p ** k for p in inv]


def goal_curve(match):
    """a0..a7 幂次去水 → {进球数: 市场概率}。这是庄家对总进球的定价判断。"""
    pairs = [(g, _odds(match.get(f"a{g}"))) for g in range(8)]
    pairs = [(g, o) for g, o in pairs if o]
    if len(pairs) < MIN_GOAL_QUOTES:
        return None
    probs = power_devig([o for _, o in pairs])
    return {g: p for (g, _), p in zip(pairs, probs)}


def crs_market_view(match):
    """正确比分全盘幂次去水 → 市场最看好的比分、方向质量分布"""
    pairs = [(s, _odds(match.get(f))) for s, f in CRS_FIELD.items()]
    pairs = [(s, o) for s, o in pairs if o]
    if len(pairs) < MIN_CRS_QUOTES:
        return None
    probs = dict(zip([s for s, _ in pairs], power_devig([o for _, o in pairs])))
    top = max(probs, key=probs.get)
    return {
        "top_score": top,
        "top_direction": _direction_of(top),
        "top_prob": round(probs[top], 4),
        "direction_mass": {d: round(sum(p for s, p in probs.items()
                                        if _direction_of(s) == d), 4)
                           for d in ("home", "draw", "away")},
        "top_scores": [{"score": s, "prob": round(p, 4)}
                       for s, p in sorted(probs.items(), key=lambda x: -x[1])[:6]],
        "probs": probs,
        "quote_count": len(pairs),
    }


def market_anchors(match):
    """从赔率结构提取庄家定盘锚点（纯市场事实，不含足球判断）"""
    a = {g: _odds(match.get(f"a{g}")) for g in range(8)}
    curve = goal_curve(match)

    expected = mode = p_small = p_big = None
    if curve:
        expected = round(sum(g * p for g, p in curve.items()), 2)
        mode = max(curve, key=curve.get)
        p_small = round(sum(p for g, p in curve.items() if g <= 2), 4)
        p_big = round(sum(p for g, p in curve.items() if g >= 4), 4)

    slope = (a[5] / a[4]) if (a.get(4) and a.get(5)) else None
    small_anchor = bool(a.get(0) and a[0] <= SMALL_BALL_A0_MAX)
    big_anchor = bool(a.get(4) and a[4] <= BIG_BALL_A4_MAX
                      and slope is not None and slope <= BIG_BALL_SLOPE_MAX)

    return {
        "policy": VERSION,
        "total_goal_odds": {str(g): a.get(g) for g in range(8)},
        "expected_goals": expected,
        "mode_goals": mode,
        "p_under_3": p_small,
        "p_over_4": p_big,
        "a5_over_a4": round(slope, 3) if slope else None,
        "small_ball_anchor": small_anchor,
        "big_ball_anchor": big_anchor,
        "reading": _anchor_reading(a, expected, mode, small_anchor, big_anchor),
        "note": "庄家定价幂次去水；低赔=庄家防赔付=他认为更可能，不等于真实概率。",
    }


def _anchor_reading(a, expected, mode, small, big):
    """生成人类可读的庄家意图解读，给前端和复盘用"""
    bits = []
    if a.get(0):
        if a[0] <= 9.0:
            bits.append(f"0球仅{a[0]:.1f}倍→庄家重防闷局，0-0/1-0土壤厚")
        elif a[0] <= SMALL_BALL_A0_MAX:
            bits.append(f"0球{a[0]:.1f}倍偏低→低比分需认真审计")
    if big:
        bits.append(f"4球{a[4]:.1f}倍且5球同压(a5/a4={a[5]/a[4]:.2f})→整簇上移，大比分是真信号")
    elif a.get(4) and a[4] > 6.5:
        bits.append(f"4球{a[4]:.1f}倍偏高→大球阻力大，压回0-3球带")
    if expected is not None:
        bits.append(f"市场期望总球{expected}，众数{mode}球")
    return "；".join(bits) if bits else "赔率结构无显著锚点"


def apply_market_refine(pred, match, *, audit_only=False):
    """挂到 score_policy.adapt_prediction 末尾的入口。

    行为：
      1. 始终注入庄家定盘锚点（总进球曲线 + CRS 市场视图），供前端与复盘
      2. AI 比分落在垃圾桶（2-1/1-2/1-1）时，用 CRS 幂次去水众数替换
      3. 替换后若比分方向与 AI 方向冲突，降级到 C 并打标签（暴露矛盾）
    """
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    ai_score = pred.get("predicted_score")
    direction = pred.get("final_direction")
    if not ai_score or "-" not in str(ai_score):
        return pred

    anchors = market_anchors(match)
    view = crs_market_view(match)
    warnings = pred.setdefault("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = []
        pred["validation_warnings"] = warnings

    is_garbage = str(ai_score) in GARBAGE_SCORES
    ai_prob = view["probs"].get(ai_score) if view else None

    pred["market_anchor_audit"] = {
        **anchors,
        "crs_top_score": view["top_score"] if view else None,
        "crs_top_direction": view["top_direction"] if view else None,
        "crs_top_prob": view["top_prob"] if view else None,
        "crs_direction_mass": view["direction_mass"] if view else None,
        "crs_top_scores": view["top_scores"] if view else [],
        "crs_quote_count": view["quote_count"] if view else 0,
        "ai_score_market_prob": round(ai_prob, 4) if ai_prob else None,
        "ai_score_is_low_confidence": is_garbage,
        "backtest_note": ("AI 2-1/1-2/1-1 三类占样本70%，方向命中仅23~37%、"
                          "精确命中<20%，由市场接管后精确命中 6.3%→14.3%"),
    }

    if audit_only:
        return pred

    # ---- 定点狙击：仅替换垃圾桶比分 ----
    if not (ENABLE_SNIPE and is_garbage and view):
        reason = ("snipe_disabled" if not ENABLE_SNIPE else
                  "ai_score_trusted" if not is_garbage else "insufficient_crs_quotes")
        pred["score_refine_audit"] = {
            "policy": VERSION, "ai_score": ai_score, "final_score": ai_score,
            "changed": False, "reason": reason,
            "market_favourite": view["top_score"] if view else None,
        }
        warnings.append(f"market_score_kept:{ai_score}|{reason}")
        pred["validation_warnings"] = list(dict.fromkeys(warnings))
        return pred

    new_score = view["top_score"]
    new_dir = _direction_of(new_score)
    shifted = new_dir != direction

    pred["predicted_score"] = new_score
    pred["predicted_label"] = new_score
    pred["final_ai_score"] = new_score
    pred["final_referee_score"] = new_score
    pred["gpt_score"] = new_score
    if shifted:
        # 比分与方向必须同步，否则前端会出现"主胜 0-2"这种自相矛盾。
        # 回测：仅在 AI 方向内替换比分的方案零增益(9→9)，全部增益来自市场
        # 连方向一起接管(精确 9→14)。故垃圾桶场次方向随市场同步改写。
        cn = {"home": "主胜", "draw": "平局", "away": "客胜"}
        pred["ai_original_direction"] = direction
        pred["final_direction"] = new_dir
        pred["result"] = cn[new_dir]
        pred["display_direction"] = cn[new_dir]
    h, a_ = _parse(new_score)
    pred["expected_total_goals"] = h + a_
    pred["btts"] = "yes" if (h > 0 and a_ > 0) else "no"
    pred["both_score"] = "是" if (h > 0 and a_ > 0) else "否"
    top = pred.get("top_score_candidates")
    if isinstance(top, list):
        rest = [t for t in top
                if (t[0] if isinstance(t, (list, tuple)) else t) != new_score]
        pred["top_score_candidates"] = [(new_score, None)] + rest[:5]

    pred["score_refine_audit"] = {
        "policy": VERSION, "ai_score": ai_score, "final_score": new_score,
        "changed": True, "reason": "ai_low_confidence_score_replaced_by_market",
        "market_favourite": new_score,
        "market_prob": view["top_prob"],
        "ai_score_market_prob": round(ai_prob, 4) if ai_prob else None,
        "direction_shift": shifted,
        "candidates": view["top_scores"],
    }
    warnings.append(
        f"market_score_sniped:{ai_score}->{new_score}"
        f"|market_prob={view['top_prob']:.3f}"
        f"|ai_prob={(f'{ai_prob:.3f}' if ai_prob else 'n/a')}"
        f"{'|direction_shift' if shifted else ''}")

    # 方向被市场改写：方向维度增益尚不显著(CI跨0)，不让它进推荐池，降到 C
    if shifted:
        rec = pred.get("recommendation") if isinstance(pred.get("recommendation"), dict) else {}
        cur = str(rec.get("tier", pred.get("recommendation_tier", "D"))).upper()
        if _TIER_ORDER.get(cur, 1) > _TIER_ORDER[CONFLICT_MAX_TIER]:
            rec["tier"] = CONFLICT_MAX_TIER
            pred["recommendation_tier"] = CONFLICT_MAX_TIER
        rec["is_recommended"] = False
        tags = rec.setdefault("risk_tags", [])
        if isinstance(tags, list):
            tags.append("market_direction_shift")
        pred["recommendation"] = rec
        pred["recommend_gate_pass"] = False
        reasons = pred.setdefault("recommend_gate_reasons", [])
        if isinstance(reasons, list):
            reasons.append("market_direction_shift")
        warnings.append(f"market_direction_shift:ai={direction}|market={new_dir}")

    pred["validation_warnings"] = list(dict.fromkeys(warnings))
    return pred
