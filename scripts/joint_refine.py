"""Select one published score and a separately accountable prematch challenger."""
from __future__ import annotations

try:
    from .draw_evidence import scoring_paths
    from .joint_score_matrix import solve_matrix, N, VERSION as MATRIX_VERSION
except ImportError:
    from draw_evidence import scoring_paths
    from joint_score_matrix import solve_matrix, N, VERSION as MATRIX_VERSION

VERSION = "joint-refine-v30"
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
    if _ORDER.get(cur, 1) > _ORDER[tier] or _ORDER[tier] <= _ORDER[CONFLICT_MAX_TIER]:
        from scripts.gates import record_gate
        record_gate(pred, tag, reason, tier)


def challenger(model, reference, pred):
    """Compare directly priced opposite-result and 4+ scenarios at the same cutoff."""
    quoted = model['quoted_scores']
    if len(model['markets_used']) < 2 or not quoted:
        return None
    proposals = {c['score']: c for c in pred.get('risk_score_candidates', [])
                 if isinstance(c, dict) and isinstance(c.get('score'), str) and c.get('reason')}
    ranked = []
    for (home, away), prob in model['P'].items():
        score = f'{home}-{away}'
        reverse = _dir(score) != _dir(reference)
        if score == reference or score not in quoted or not (reverse or home + away >= 4):
            continue
        ranked.append((prob, score, reverse))
    if not ranked:
        return None
    best = max(row[0] for row in ranked)
    # Within the price-supported cluster prefer a reasoned GPT countercase.
    prob, score, reverse = max((row for row in ranked if row[0] >= 0.8 * best),
                               key=lambda row: (row[1] in proposals, row[0], row[1]))
    return {'score': score, 'kind': '逆向结果' if reverse else '四球以上',
            'quoted_odds': quoted[score], 'matrix_weight': round(prob, 6),
            'reviewed': score in proposals,
            'trigger': (proposals.get(score) or {}).get('reason') or
                       ('跟踪让球方向能否支持逆向结果' if reverse else '跟踪四球以上各档报价是否仍获支持'),
            'invalidation': '复核新报价后，若该比分跌出同类候选权重首位的八成范围，撤回这一情景。'}


def supported_draw(samples, quoted_scores):
    """Only allow a matrix switch to 1-1 when both scoring paths have evidence."""
    if '1-1' not in quoted_scores:
        return False
    for side in ('home', 'away'):
        row = samples.get(side) or {}
        n = row.get('n')
        if type(n) is not int or n < 2:
            return False
        if not all(type(row.get(k)) is int and 0 < row[k] <= n for k in ('scored', 'conceded')):
            return False
    return True


def apply_joint_refine(pred, match, *, audit_only=False):
    if not isinstance(pred, dict) or pred.get("is_abstain"):
        return pred
    ai = pred.get("predicted_score")
    direction = pred.get("final_direction")
    if not ai or "-" not in str(ai):
        return pred

    scenarios = {"policy": VERSION, "gpt": ai, "primary": ai, "challenger": None,
                 "status": "insufficient_quotes", "selection": "gpt", "cutoff": pred.get("analysis_cutoff")}
    pred["score_scenarios"] = scenarios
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
        "matrix_top_scores": s["top_scores"], "basis": s.get("basis", "1x2"),
        "matrix_direction_probs": s["direction_probs"],
        "matrix_total_goals_curve": s["total_goals_curve"],
        "matrix_expected_goals": s["expected_goals"],
        "matrix_btts_prob": s["btts_prob"],
        "lambda": s["lambda"], "handicap_line": s["handicap_line"],
        "markets_used": s["markets_used"], "residuals": s["residuals"],
        "incoherence": incoh,
        "coherence_grade": "low" if incoh < LOW_COHERENCE_MAX else "high",
        "correct_score_mode": s["correct_score_mode"],
        "coherence_note": "残差衡量同组报价在有限比分格内的拟合差异。单次报价无法核实资金流。",

    }
    pred["joint_matrix_audit"] = audit

    # A. 比分狙击
    has_depth = len(s["markets_used"]) >= 2 and any(k in s["markets_used"] for k in ("正确比分", "总进球"))
    if audit_only:
        mode = s['top_scores'][0]['score']
        scenarios.update(matrix_agrees=mode == ai, matrix_candidate=mode)
        if mode == '1-1' and ai != mode:
            samples = (pred.get('score_comparison') or {}).get('one_one_evidence') or {}
            if not supported_draw(samples, s['quoted_scores']):
                scenarios['matrix_veto'] = {'score': mode, 'reason': 'draw_evidence_insufficient'}
        pred['score_refine_audit'] = {'policy': VERSION, 'ai_score': ai, 'final_score': ai,
                                      'changed': False, 'direction_shift': False,
                                      'reason': 'matrix_comparison_only' if has_depth else 'insufficient_markets'}
    elif ENABLE and has_depth and str(ai) in GARBAGE_SCORES:
        new = s["top_scores"][0]["score"]
        alt = challenger(s, new, pred)
        # A near-modal, directly quoted high-goal or countercase can lead when
        # the referee supplied a concrete trigger and both score and totals exist.
        promote = (alt and alt["reviewed"] and "总进球" in s["markets_used"] and
                   alt["matrix_weight"] >= 0.9 * max(s["P"].values()))
        if promote:
            new = alt["score"]
            scenarios["promoted_candidate"] = alt
        scenarios["selection"] = "reviewed_challenger" if promote else "matrix_mode"
        if new == "1-1":
            samples = (pred.get("score_comparison") or {}).get("one_one_evidence") or {}
            checks = scoring_paths(samples)
            scenarios["one_one_check"] = {"before_matrix": ai, "at_matrix": new, "scoring_paths": checks}
            if any(v != "observed_in_both_samples" for v in checks.values()):
                warnings.append("one_one_team_scoring_evidence_incomplete")
            # An unsupported matrix draw used to overwrite a directional verdict.
            if ai != new and not supported_draw(samples, s['quoted_scores']):
                scenarios['matrix_veto'] = {'score': new, 'reason': 'draw_evidence_insufficient'}
                scenarios.pop('promoted_candidate', None)
                new = ai
                _cap(pred, CONFLICT_MAX_TIER, 'unverified_matrix_draw', 'unverified_matrix_draw')
        if new == ai:
            scenarios['selection'] = 'gpt'
            scenarios.pop('promoted_candidate', None)
            scenarios['matrix_agrees'] = s['top_scores'][0]['score'] == ai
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
            "changed":new != ai,"market_prob":round(s["P"][h, a], 4),
            "direction_shift":shifted,"candidates":s["top_scores"][:6]}
        if new != ai:
            risks = pred.get('risk_score_candidates') or []
            remaining = [item for item in risks if (item.get('score') if isinstance(item, dict) else item) != new]
            if len(remaining) < len(risks):
                scenarios['original_risk_scores'] = risks
                pred['risk_score_candidates'] = remaining
            warnings.append(f"joint_score_sniped:{ai}->{new}|prob={s['P'][h,a]:.3f}"
                            f"{'|dir_shift' if shifted else ''}")
        else:
            pred['score_refine_audit']['reason'] = ('draw_evidence_insufficient' if 'matrix_veto' in scenarios
                                                    else 'matrix_agrees' if scenarios.get('matrix_agrees') else 'kept_gpt')
        if shifted:
            cn={"home":"主胜","draw":"平局","away":"客胜"}
            pred["ai_original_direction"]=direction
            pred["final_direction"]=nd; pred["result"]=cn[nd]; pred["display_direction"]=cn[nd]
            _cap(pred, CONFLICT_MAX_TIER, "joint_direction_shift", "joint_direction_shift")
    else:
        pred["score_refine_audit"]={"policy":VERSION,"ai_score":ai,"final_score":ai,
            "changed":False,"reason":"snipe_disabled" if not ENABLE else ("ai_score_trusted" if has_depth else "insufficient_markets")}
        warnings.append(f"joint_score_kept:{ai}")

    # B. 不自洽度风控
    if len(s["markets_used"]) >= 2 and incoh < LOW_COHERENCE_MAX:
        _cap(pred, LOW_COH_MAX_TIER, "low_coherence_consensus", "low_coherence_ai_direction_weak")
        warnings.append(f"low_coherence:{incoh:.3f}<{LOW_COHERENCE_MAX}")

    scenarios["primary"] = pred["predicted_score"]
    scenarios["challenger"] = challenger(s, scenarios["primary"], pred) if has_depth else None
    if scenarios["challenger"]:
        scenarios["status"] = "paired"
    scenarios.setdefault("selection", "gpt")
    pred["validation_warnings"]=list(dict.fromkeys(warnings))
    return pred
