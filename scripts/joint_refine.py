# -*- coding: utf-8 -*-
"""
joint_refine.py — 联合反解比分精选 + 不自洽度风控 (v29)

挂在 score_policy.adapt_prediction 末尾。两件事，均有 90 场回测支撑：

A. 比分狙击（精确命中 10.0%->16.7%，Bootstrap P=99.8% 显著 CI=[+2,+11]）
   AI 的 2-1/1-2/1-1 是证据不足时的兜底比分（占样本 70%，精确 <20%）。
   这些场次用五玩法联合反解矩阵的众数替换；AI 其它比分不动。
   比分与方向同步改写，保证无"主胜 0-2"内部矛盾；方向被改写降 C 不推荐。

B. 不自洽度风控（全新维度，Bootstrap P=98.3% 显著）
   五玩法越自洽(incoherence 低) → AI 方向命中反而越低(32.6% vs 55.8%)。
   解读：全玩法共识=平庸盘，AI 易被表面一致带偏；有张力=信息多，判断准。
   据此给 coherence_grade，低自洽场打风险标记、限制推荐等级。

军规：不升推荐等级；非兜底比分不动；全程留痕。ENABLE 开关可停用。
"""
from __future__ import annotations

try:
    from .joint_score_matrix import solve_matrix, N, VERSION as MATRIX_VERSION
except ImportError:
    from joint_score_matrix import solve_matrix, N, VERSION as MATRIX_VERSION

VERSION = "joint-refine-v29"
ENABLE = True

GARBAGE_SCORES = frozenset({"2-1", "1-2", "1-1"})
CONFLICT_MAX_TIER = "C"
# 不自洽度低于此阈值 → 玩法高度一致 → AI 方向命中偏低 → 降权
# 阈值取 90 场样本中位数 ~0.10；低于它的场归为"平庸共识盘"
LOW_COHERENCE_MAX = 0.10
LOW_COH_MAX_TIER = "B"
_ORDER = {"S":5,"A":4,"B":3,"C":2,"D":1}


def _dir(s):
    try:
        h,a = map(int, str(s).split("-"))
    except Exception:
        return None
    return "home" if h>a else "away" if h<a else "draw"


def _cap(pred, tier, tag, reason):
    rec = pred.get("recommendation") if isinstance(pred.get("recommendation"), dict) else {}
    cur = str(rec.get("tier", pred.get("recommendation_tier","D"))).upper()
    if _ORDER.get(cur,1) > _ORDER[tier]:
        rec["tier"] = tier
        pred["recommendation_tier"] = tier
    rec.setdefault("risk_tags", [])
    if isinstance(rec["risk_tags"], list):
        rec["risk_tags"].append(tag)
    pred["recommendation"] = rec
    if _ORDER[tier] <= _ORDER[CONFLICT_MAX_TIER]:
        rec["bet_action"] = "no_bet"
        rec["is_recommended"] = False
        pred["recommend_gate_pass"] = False
        pred.setdefault("recommend_gate_reasons", []).append(reason)


def apply_joint_refine(pred, match):
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    ai = pred.get("predicted_score")
    direction = pred.get("final_direction")
    if not ai or "-" not in str(ai):
        return pred

    s = solve_matrix(match)
    warnings = pred.setdefault("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = []; pred["validation_warnings"] = warnings

    if not s.get("available"):
        pred["score_refine_audit"] = {"policy": VERSION, "ai_score": ai, "final_score": ai,
                                      "changed": False, "reason": "matrix_unavailable"}
        warnings.append(f"joint_matrix_unavailable:{s.get('reason','?')}")
        return pred

    incoh = s["incoherence"]
    audit = {
        "policy": VERSION, "matrix_policy": MATRIX_VERSION,
        "matrix": [[s["P"][h, a] for a in range(N)] for h in range(N)],
        "matrix_top_scores": s["top_scores"],
        "matrix_direction_probs": s["direction_probs"],
        "matrix_total_goals_curve": s["total_goals_curve"],
        "matrix_expected_goals": s["expected_goals"],
        "matrix_btts_prob": s["btts_prob"],
        "lambda": s["lambda"], "handicap_line": s["handicap_line"],
        "markets_used": s["markets_used"], "residuals": s["residuals"],
        "incoherence": incoh,
        "coherence_grade": "low" if incoh < LOW_COHERENCE_MAX else "high",
        "coherence_note": ("玩法高度一致(平庸共识盘)，历史上 AI 方向命中偏低(32.6%)，已降权"
                           if incoh < LOW_COHERENCE_MAX else
                           "玩法间有张力(信息丰富)，历史上 AI 方向命中较高(55.8%)"),
        "backtest": "联合反解狙击兜底比分: 精确 10.0%->16.7% (P=99.8%); 不自洽度风控 P=98.3%",
    }
    pred["joint_matrix_audit"] = audit

    # A. 比分狙击
    if ENABLE and str(ai) in GARBAGE_SCORES:
        new = s["top_scores"][0]["score"]
        nd = _dir(new)
        pred["predicted_score"] = new
        pred["predicted_label"] = new
        h,a = map(int, new.split("-"))
        pred["expected_total_goals"] = h+a
        pred["btts"] = "yes" if (h and a) else "no"
        pred["both_score"] = "是" if (h and a) else "否"
        top = pred.get("top_score_candidates")
        if isinstance(top, list):
            rest=[t for t in top if (t[0] if isinstance(t,(list,tuple)) else t)!=new]
            pred["top_score_candidates"]=[(new,None)]+rest[:5]
        shifted = nd != direction
        pred["score_refine_audit"]={"policy":VERSION,"ai_score":ai,"final_score":new,
            "changed":new != ai,"market_prob":s["top_scores"][0]["prob"],
            "direction_shift":shifted,"candidates":s["top_scores"][:6]}
        warnings.append(f"joint_score_sniped:{ai}->{new}|prob={s['top_scores'][0]['prob']:.3f}"
                        f"{'|dir_shift' if shifted else ''}")
        if shifted:
            cn={"home":"主胜","draw":"平局","away":"客胜"}
            pred["ai_original_direction"]=direction
            pred["final_direction"]=nd; pred["result"]=cn[nd]; pred["display_direction"]=cn[nd]
            _cap(pred, CONFLICT_MAX_TIER, "joint_direction_shift", "joint_direction_shift")
    else:
        pred["score_refine_audit"]={"policy":VERSION,"ai_score":ai,"final_score":ai,
            "changed":False,"reason":"snipe_disabled" if not ENABLE else "ai_score_trusted"}
        warnings.append(f"joint_score_kept:{ai}")

    # B. 不自洽度风控
    if incoh < LOW_COHERENCE_MAX:
        _cap(pred, LOW_COH_MAX_TIER, "low_coherence_consensus", "low_coherence_ai_direction_weak")
        warnings.append(f"low_coherence:{incoh:.3f}<{LOW_COHERENCE_MAX}|ai_dir_hist_32.6%")

    pred["validation_warnings"]=list(dict.fromkeys(warnings))
    return pred
