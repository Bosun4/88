#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比分选择引擎 v2.0 - 解决"全是2-1"问题

核心思路：
1. 基于进攻能力而非纯赔率选择比分
2. 识别碾压局、大球趋势、均势对抗三种场景
3. 扩展比分候选池到17个核心比分
4. 动态调节保守度（不再一刀切）

比分池：
- 主胜: 1-0, 2-0, 3-0, 4-0, 2-1, 3-1, 4-1, 3-2, 4-2, 胜其他
- 平局: 0-0, 1-1, 2-2, 3-3, 平其他
- 客胜: 0-1, 0-2, 1-2, 0-3, 1-3, 2-3, 负其他
"""

from typing import Dict, Any, List, Tuple, Optional
import copy
from collections import Counter
import math
import re


def _number(value, default=0.0):
    try:
        n = float(value)
        return n if math.isfinite(n) and not isinstance(value, bool) else default
    except (ValueError, TypeError, OverflowError):
        return default


def _direction(score):
    if not isinstance(score, str) or not re.fullmatch(r"[0-9]{1,2}-[0-9]{1,2}", score):
        return None
    h, a = map(int, score.split('-'))
    return 'home' if h > a else 'away' if h < a else 'draw'


def _fallback(direction):
    return {'home': '1-0', 'away': '0-1'}.get(direction, '1-1') if isinstance(direction, str) else '1-1'


def _nearby(score, direction):
    h, a = map(int, score.split('-'))
    def distance(candidate):
        x, y = map(int, candidate.split('-'))
        return abs(x-h) + abs(y-a), abs(x+y-h-a)
    return sorted((s for s in ScoreSelectorV2.SCORE_POOL[direction] if s != score), key=distance)


def _diversify(candidates, direction):
    ranked = [dict(x) if isinstance(x, dict) else {'score': x} for x in candidates or ()]
    for x in ranked:
        x.setdefault('score', x.get('ai_score'))
    ranked = [x for x in ranked if _direction(x['score'])]
    if (len(ranked) >= 3 and ranked[0]['score'] == ranked[1]['score'] == ranked[2]['score']
            and direction in ScoreSelectorV2.SCORE_POOL):
        adjacent = _nearby(ranked[0]['score'], direction)[0]
        ranked[2] = {'score': adjacent, 'source': 'adjacent_pool', 'logic': '重复候选的同方向邻近对照'}
    return ranked


class MatchContext:
    """比赛上下文分析"""

    def __init__(self, match_obj: Optional[Dict[str, Any]] = None, **fields):
        match_obj = {**(match_obj or {}), **fields}
        self.match_obj = match_obj
        self.league = str(match_obj.get("league", "")).upper()

        # 核心数据
        self.handicap = self._parse_handicap(match_obj.get("give_ball", ""))
        self.strength_diff = abs(_number(match_obj.get("strength_diff"), 0))
        self.sp_home = _number(match_obj.get("sp_home"), 2.5)
        self.sp_away = _number(match_obj.get("sp_away"), 2.5)
        self.sp_draw = _number(match_obj.get("sp_draw"), 3.0)

        # 大球信号
        self.a4 = _number(match_obj.get("a4"), 0)
        self.a5 = _number(match_obj.get("a5"), 0)
        self.a6 = _number(match_obj.get("a6"), 0)
        self.a7 = _number(match_obj.get("a7"), 0)

        # 计算派生指标
        self.attack_score = self._calculate_attack_score()
        self.match_type = self._classify_match_type()
        self.expected_goals = self._estimate_expected_goals()
        self.btts_probability = self._estimate_btts_probability()
        observed = _number(match_obj.get('btts_rate'), -1)
        if 0 <= observed <= 1:
            self.btts_probability = observed

    def _parse_handicap(self, give_ball: str) -> float:
        """解析盘口"""
        if not give_ball or give_ball == "平手":
            return 0.0
        try:
            # 提取数字 (如 "-1.5" 或 "受让0.5")
            import re
            nums = re.findall(r'[-+]?\d+\.?\d*', str(give_ball))
            if nums:
                return float(nums[0])
        except (ValueError, TypeError):
            pass
        return 0.0

    def _calculate_attack_score(self) -> float:
        """计算进攻能力分数 (0-100)

        综合考虑：
        - 盘口 (±2.0 = ±20分)
        - 实力差 (±1.0 = ±15分)
        - 赔率隐含概率
        - 大球信号
        """
        score = 50.0  # 基准

        # 盘口贡献 (-2.0到+2.0映射到30-70)
        if self.handicap:
            score += self.handicap * 10  # -2.0→-20, +2.0→+20

        # 实力差贡献
        score += self.strength_diff * 15

        # 赔率贡献
        if self.sp_home > 0 and self.sp_away > 0:
            home_prob = 1 / self.sp_home
            away_prob = 1 / self.sp_away
            prob_diff = (home_prob - away_prob) * 50
            score += prob_diff

        # 大球信号贡献
        if self.a4 > 0 and self.a5 > 0:
            big_goal_signal = min((self.a5 / self.a4) / 1.5, 1.0) * 10
            score += big_goal_signal

        return max(0, min(100, score))

    def _classify_match_type(self) -> str:
        """分类比赛类型

        Returns:
            "crushing": 碾压局 (盘口≥1.5或进攻分≥70)
            "balanced": 均势 (进攻分40-60)
            "defensive": 防守型 (意甲/法甲+低BTTS)
            "big_goal": 大球趋势 (德甲/荷甲+高a5/a4)
        """
        # 碾压局判定
        if abs(self.handicap) >= 1.5 or self.attack_score >= 70 or self.attack_score <= 30:
            return "crushing"

        # 大球联赛判定
        high_scoring_leagues = ["德甲", "BUNDESLIGA", "荷甲", "EREDIVISIE", "挪超"]
        if any(lg in self.league for lg in high_scoring_leagues):
            if self.a4 > 0 and self.a5 / self.a4 >= 1.3:
                return "big_goal"

        # 防守联赛判定
        defensive_leagues = ["意甲", "SERIE A", "法甲", "LIGUE 1"]
        if any(lg in self.league for lg in defensive_leagues):
            return "defensive"

        # 均势判定
        if 40 <= self.attack_score <= 60:
            return "balanced"

        return "balanced"

    def _estimate_expected_goals(self) -> float:
        """估算预期总进球数"""
        # 基于联赛平均 + 盘口调节
        league_avg = {
            "德甲": 3.1, "BUNDESLIGA": 3.1,
            "荷甲": 3.2, "EREDIVISIE": 3.2,
            "英超": 2.8, "PREMIER": 2.8,
            "西甲": 2.6, "LALIGA": 2.6,
            "意甲": 2.4, "SERIE": 2.4,
            "法甲": 2.7, "LIGUE": 2.7,
        }

        base = 2.7
        for key, avg in league_avg.items():
            if key in self.league:
                base = avg
                break

        # 盘口调节：大盘口通常进球多
        if abs(self.handicap) >= 1.5:
            base += 0.3

        # 大球信号调节
        if self.a4 > 0 and self.a5 > 0:
            if self.a5 / self.a4 >= 1.5:
                base += 0.5

        return base

    def _estimate_btts_probability(self) -> float:
        """估算BTTS概率 (0-1)"""
        # 基于联赛基线
        league_btts = {
            "德甲": 0.65, "BUNDESLIGA": 0.65,
            "荷甲": 0.68, "EREDIVISIE": 0.68,
            "英超": 0.58, "PREMIER": 0.58,
            "意甲": 0.48, "SERIE": 0.48,
        }

        base = 0.55
        for key, prob in league_btts.items():
            if key in self.league:
                base = prob
                break

        # 碾压局降低BTTS
        if abs(self.handicap) >= 2.0:
            base *= 0.7

        return base


class ScoreSelectorV2:
    """比分选择引擎v2.0"""

    # 完整比分池（优先级排序）
    SCORE_POOL = {
        "home": [
            "2-1", "2-0", "1-0", "3-1", "3-0",  # 高频主胜
            "3-2", "4-1", "4-0", "4-2", "5-0"   # 大球主胜
        ],
        "draw": [
            "1-1", "0-0", "2-2", "3-3"           # 平局
        ],
        "away": [
            "1-2", "0-1", "0-2", "1-3", "0-3",   # 客胜
            "2-3", "1-4", "0-4", "2-4"           # 大球客胜
        ]
    }

    def __init__(self, context: MatchContext):
        self.ctx = context

    def select_score(self, direction: str, ai_top3: List[Dict[str, Any]] = None) -> str:
        """选择最终比分

        Args:
            direction: "home"/"draw"/"away"
            ai_top3: AI给出的top3候选 (可选)

        Returns:
            最终比分字符串
        """
        if direction not in self.SCORE_POOL:
            return _fallback(direction)
        candidates = self._generate_candidates(direction, ai_top3)
        choose = {'crushing': self._select_for_crushing, 'big_goal': self._select_for_big_goal,
                  'defensive': self._select_for_defensive}.get(self.ctx.match_type, self._select_for_balanced)
        selected = choose(direction, candidates)
        return selected if selected in candidates else candidates[0] if candidates else _fallback(direction)

    def _generate_candidates(self, direction: str, ai_top3: List[Dict[str, Any]] = None) -> List[str]:
        ranked = _diversify(ai_top3, direction)
        self.candidates = ranked
        pool = [r['score'] for r in ranked if _direction(r['score']) == direction]
        return list(dict.fromkeys(pool + self.SCORE_POOL.get(direction, [])))

    def _extract_score(self, candidate: Dict[str, Any]) -> str:
        """从候选中提取比分"""
        return str(candidate.get("score", candidate.get("ai_score", "")))

    def _select_for_crushing(self, direction: str, candidates: List[str]) -> str:
        return self._within(direction, candidates, self._prefer_crushing(direction, candidates))

    def _prefer_crushing(self, direction: str, candidates: List[str]) -> str:
        """碾压局选择：倾向大比分"""
        if direction == "home":
            # 主场碾压：优先4-0/3-0/4-1
            if self.ctx.handicap >= 2.0:
                return "4-0" if self.ctx.btts_probability < 0.4 else "4-1"
            elif self.ctx.handicap >= 1.5:
                return "3-0" if self.ctx.btts_probability < 0.5 else "3-1"
            else:
                return "2-0" if self.ctx.btts_probability < 0.6 else "2-1"

        elif direction == "away":
            # 客场碾压
            if abs(self.ctx.handicap) >= 2.0:
                return "0-4" if self.ctx.btts_probability < 0.4 else "1-4"
            elif abs(self.ctx.handicap) >= 1.5:
                return "0-3" if self.ctx.btts_probability < 0.5 else "1-3"
            else:
                return "0-2" if self.ctx.btts_probability < 0.6 else "1-2"

        else:  # draw (碾压局不应该平局，保守选择)
            return "1-1"

    def _select_for_big_goal(self, direction: str, candidates: List[str]) -> str:
        return self._within(direction, candidates, self._prefer_big_goal(direction, candidates))

    def _prefer_big_goal(self, direction: str, candidates: List[str]) -> str:
        """大球趋势选择：倾向3-2/4-2"""
        if direction == "home":
            # 大球主胜：优先3-2/4-2/4-1
            if self.ctx.expected_goals >= 3.5:
                return "3-2" if self.ctx.btts_probability >= 0.65 else "4-1"
            elif self.ctx.expected_goals >= 3.0:
                return "3-1" if self.ctx.btts_probability >= 0.60 else "3-0"
            else:
                return "2-1"

        elif direction == "away":
            if self.ctx.expected_goals >= 3.5:
                return "2-3" if self.ctx.btts_probability >= 0.65 else "1-4"
            elif self.ctx.expected_goals >= 3.0:
                return "1-3" if self.ctx.btts_probability >= 0.60 else "0-3"
            else:
                return "1-2"

        else:  # draw
            # 大球平局：2-2/3-3
            if self.ctx.expected_goals >= 3.5:
                return "3-3"
            elif self.ctx.expected_goals >= 3.0:
                return "2-2"
            else:
                return "1-1"

    def _select_for_defensive(self, direction: str, candidates: List[str]) -> str:
        return self._within(direction, candidates, self._prefer_defensive(direction, candidates))

    def _prefer_defensive(self, direction: str, candidates: List[str]) -> str:
        """防守型选择：倾向低比分"""
        if direction == "home":
            # 防守型主胜：1-0/2-0优先
            if self.ctx.btts_probability < 0.45:
                return "1-0" if self.ctx.handicap < 1.0 else "2-0"
            else:
                return "2-1" if self.ctx.handicap < 1.0 else "3-1"

        elif direction == "away":
            if self.ctx.btts_probability < 0.45:
                return "0-1" if abs(self.ctx.handicap) < 1.0 else "0-2"
            else:
                return "1-2" if abs(self.ctx.handicap) < 1.0 else "1-3"

        else:  # draw
            return "0-0" if self.ctx.expected_goals < 2.2 else "1-1"

    def _select_for_balanced(self, direction: str, candidates: List[str]) -> str:
        if direction == 'draw':
            target = '0-0' if self.ctx.expected_goals < 2.3 or self.ctx.btts_probability < .35 else '1-1'
        else:
            attack = self.ctx.attack_score if direction == 'home' else 100 - self.ctx.attack_score
            depth = abs(self.ctx.handicap)
            both = self.ctx.btts_probability >= (.55 if attack >= 60 else .60)
            margin = 2 if depth >= 1 and attack >= 55 else 1
            if not both and attack >= 60:
                margin = 2
            winner, loser = int(both) + margin, int(both)
            target = f'{winner}-{loser}' if direction == 'home' else f'{loser}-{winner}'
        return self._within(direction, candidates, target)

    @staticmethod
    def _within(direction, candidates, target):
        valid = [s for s in candidates if _direction(s) == direction]
        if not valid:
            return _fallback(direction)
        if target in valid:
            return target
        return next((s for s in _nearby(target, direction) if s in valid), valid[0])


def _select_with_context(context: MatchContext, direction: str, ai_top3) -> Tuple[str, Dict[str, Any]]:
    selector = ScoreSelectorV2(context)

    score = selector.select_score(direction, ai_top3)

    info = {
        "match_type": context.match_type,
        "attack_score": round(context.attack_score, 2),
        "expected_goals": round(context.expected_goals, 2),
        "btts_probability": round(context.btts_probability, 2),
        "handicap": context.handicap,
        "selection_reason": f"{context.match_type}_logic"
    }

    ranked = getattr(selector, 'candidates', [])
    if len(ranked) >= 3 and ranked[2].get('source') == 'adjacent_pool':
        info['collapse_mitigation'] = {'action': 'diversify_candidates', 'candidate': ranked[2]['score']}
        info['top3_candidates'] = ranked[:3]
    return score, info


def _candidate_report(context: MatchContext, candidates, fallback_score: str) -> dict:
    """Adapt the documented recent-form inputs to the existing scenario selectors."""
    context = copy.copy(context)
    ranked = []
    for item in candidates or ():
        if isinstance(item, dict) and re.fullmatch(r"[0-9]+-[0-9]+", str(item.get("score", ""))):
            ranked.append({**item, "source": item.get("source", item.get("logic", "ai"))})
    anchor = ranked[0]["score"] if ranked else fallback_score
    home, away = map(int, anchor.split("-"))
    direction = "draw" if home == away else ("home" if home > away else "away")

    ranked = _diversify(ranked, direction)
    # The report accepts observed BTTS and total goals as documented in the v27 guide.
    btts = context.match_obj.get("btts_rate")
    goals = context.match_obj.get("recent_avg_goals")
    if btts is not None and goals is not None:
        btts, goals = float(btts), float(goals)
        if not (0 <= btts <= 1 and math.isfinite(goals) and goals >= 0):
            raise ValueError("Expected btts_rate in [0, 1] and non-negative recent_avg_goals")
        context.btts_probability = btts
        context.expected_goals = goals
        if context.match_type == "balanced":
            if btts < 0.35 and goals < 1.8:
                context.match_type = "defensive"
            elif btts > 0.65 and goals > 3.0 and 40 <= context.attack_score <= 60:
                context.match_type = "big_goal"

    # A signed home giving line in the report denotes the depth of the favourite's handicap.
    signed_handicap = context.handicap
    if context.match_type == "crushing" and direction == "home":
        context.handicap = abs(signed_handicap)
    selected, info = _select_with_context(context, direction, ranked)
    info["handicap"] = signed_handicap
    score = selected if ranked else fallback_score
    return {
        "final_score": score, "match_type": info["match_type"],
        "logic": info["selection_reason"] if ranked else "fallback",
        "confidence": next((c.get("confidence") for c in ranked if c["score"] == score), None),
        "top3_candidates": ranked[:3], "all_candidates": ranked,
        "scenario_analysis": info,
    }


def select_final_score_v2(match_obj=None, direction=None, ai_top3=None, *,
                          context=None, ai_candidates=None, fallback_score=None):
    """Return (score, info) for match dictionaries, or a report for the MatchContext API."""
    if context is None and isinstance(match_obj, MatchContext):
        context = match_obj
    if context is not None:
        candidates = ai_candidates if ai_candidates is not None else direction if isinstance(direction, (tuple, list)) else ai_top3
        if isinstance(ai_top3, str):
            fallback_score = ai_top3  # Historical third positional argument.
            if candidates is ai_top3:
                candidates = []
        requested = direction if isinstance(direction, str) else context.match_obj.get('direction')
        return _candidate_report(context, candidates, _fallback(requested) if fallback_score is None else fallback_score)
    candidates = ai_top3 if ai_top3 is not None else ai_candidates
    ctx = MatchContext(match_obj)
    score, info = _select_with_context(ctx, direction, candidates)
    if not any(_direction(c['score']) == direction for c in _diversify(candidates, direction)) or direction not in ScoreSelectorV2.SCORE_POOL:
        score = _fallback(direction) if fallback_score is None else fallback_score
        info['selection_reason'] = 'fallback'
    return score, info


def validate_score_distribution(predictions: list) -> list:
    """Limit concentration within a fresh round. Never change a direction or reuse a veto.

    Only ranked alternatives qualify. A repeated AI list can supply a nearby
    pool option for a plain selector, never an invented panel recommendation.
    """
    active = []
    for row in predictions:
        p = row.get('prediction', row) if isinstance(row, dict) else None
        if (not isinstance(p, dict) or p.get('is_abstain') or p.get('prematch_status', 'eligible') != 'eligible'
                or p.get('locked_at') or row.get('locked_at_utc') or row.get('is_archived') or p.get('is_archived')):
            continue
        score = p.get('predicted_score')
        if _direction(score) and _direction(score) == (p.get('final_direction') or p.get('direction')):
            active.append((row, p))
    counts = Counter(p['predicted_score'] for _, p in active)
    limit = len(active)*2//5
    initial = counts.copy()
    # Protect stronger calls. Input order breaks ties so reporting is deterministic.
    for row, p in sorted(active, key=lambda x: (bool(x[1].get('recommend_gate_pass')), _number(x[1].get('confidence')))):
        old = p['predicted_score']
        if counts[old] <= limit or initial[old] <= limit or p.get('collapse_mitigation'):
            continue
        if p.get('analysis_policy') in ('score-first-v36', 'score-first-v37'):
            if len(active) >= 5:
                p['collapse_mitigation'] = dict(original=old, count=initial[old], sample=len(active),
                                                limit=limit, action='review_only', replacement=None)
            continue  # other fixtures are not evidence for this one
        direction = _direction(old)
        ranked = p.get('top3') or p.get('ai_top3') or []
        panel = str(p.get('analysis_policy', '')).startswith('score-first-')
        case = p.get('score_scenarios') or {}
        audit = case.get('transition_review') or {}
        excluded = set(audit.get('excluded') or [])
        veto = case.get('matrix_veto') or {}
        excluded.add(veto.get('score') if isinstance(veto, dict) else str(veto))
        excluded.add((case.get('challenger') or {}).get('score'))
        excluded.update(x.get('score') for x in audit.get('comparisons', []) if x.get('blocked'))
        proposed = _diversify(ranked, direction)
        options = [x['score'] for x in proposed if _direction(x['score']) == direction and x['score'] != old
                   and x['score'] not in excluded and counts[x['score']] < limit
                   and (not panel or x.get('source') != 'adjacent_pool')]
        # The first adjacent choice can itself reach the cap. Only the plain
        # selector may fill a duplicate slot from its own pool.
        if not panel and not options and len(proposed) >= 3 and proposed[2].get('source') == 'adjacent_pool':
            for candidate in _nearby(old, direction):
                if candidate not in excluded and counts[candidate] < limit:
                    proposed[2]['score'] = candidate
                    options.append(candidate)
                    break
        if panel and (not audit.get('reviewed') or audit.get('action') == 'promote' or p.get('recommend_gate_pass')
                      or (p.get('official_comparison') or {}).get('line_changed')):
            options = []
        new = options[0] if options else None
        note = {'original': old, 'count': initial[old], 'sample': len(active), 'limit': limit,
                'action': 'same_direction_alternative' if new else 'review_only', 'replacement': new}
        p['collapse_mitigation'] = note
        if not isinstance(p.get('selection_info'), dict):
            p['selection_info'] = {}
        p['selection_info']['collapse_mitigation'] = note.copy()
        if new:
            counts[old] -= 1
            counts[new] += 1
            p['predicted_score'] = new
            if 'top3' in p or proposed:
                p['top3'] = sorted(proposed, key=lambda x: x['score'] != new)[:3]
            if panel:
                _sync_display(row, p, new)
    return predictions


def _sync_display(row, pred, score):
    """Keep derived display data in step with the score; keep all raw role reports intact."""
    from scripts.linked_markets import candidate_market_paths
    from scripts.prediction_utils import _score_btts, _score_goal_band, _score_total
    pred.update(predicted_label=score, goal_band=_score_goal_band(score), btts=_score_btts(score),
                expected_total_goals=_score_total(score), both_score='是' if _score_btts(score)=='yes' else '否')
    pred['score_scenarios'].update(primary=score, selection='collapse_mitigation')
    pred['decision_source'] = 'gpt_panel:collapse_mitigation'
    pred['score_refine_audit'] = dict(policy='distribution-v35', ai_score=pred.get('gpt_score'),
                                      final_score=score, changed=True, direction_shift=False,
                                      reason='same_direction_alternative', before_distribution=pred.get('score_refine_audit'))
    if pred.get('risk_score_candidates'):
        pred['risk_score_candidates'] = [r for r in pred['risk_score_candidates']
                                         if (r.get('score') if isinstance(r, dict) else r) != score]
    pred['top_score_candidates'] = [(x['score'], None) for x in pred['top3']]
    quotes = pred.get('market_quotes')
    if (quotes and all(isinstance(quotes.get(k), dict) for k in ('result','correct_score','handicap','total_goals'))
            and 'home_handicap' in (pred.get('linked_markets') or {})):
        pred['candidate_market_paths'] = candidate_market_paths(pred, quotes, pred['linked_markets']['home_handicap'])
    for key in ('home_dna', 'away_dna'):
        team = (pred.get('team_dna_analysis') or {}).get(key)
        if team and team.get('recent_score_counts'):
            team['observed_primary_count'] = team['recent_score_counts'].get(score, 0)
    if pred.get('elite_frontend'):
        from scripts.elite_frontend import enhance_prediction_with_elite_frontend
        enhance_prediction_with_elite_frontend(pred, row)


if __name__ == "__main__":
    # 测试用例
    test_cases = [
        {
            "name": "碾压局",
            "match": {
                "league": "英超",
                "give_ball": "-2.0",
                "strength_diff": 0.9,
                "sp_home": 1.3,
                "sp_away": 8.0,
                "a4": 10, "a5": 12
            },
            "direction": "home"
        },
        {
            "name": "大球趋势",
            "match": {
                "league": "德甲",
                "give_ball": "-0.5",
                "strength_diff": 0.3,
                "sp_home": 1.8,
                "sp_away": 3.5,
                "a4": 10, "a5": 18
            },
            "direction": "home"
        },
        {
            "name": "防守型",
            "match": {
                "league": "意甲",
                "give_ball": "-0.25",
                "strength_diff": 0.2,
                "sp_home": 2.1,
                "sp_away": 3.2,
                "a4": 5, "a5": 6
            },
            "direction": "home"
        }
    ]

    for case in test_cases:
        score, info = select_final_score_v2(case["match"], case["direction"])
        print(f"\n{case['name']}:")
        print(f"  预测比分: {score}")
        print(f"  场景类型: {info['match_type']}")
        print(f"  进攻分数: {info['attack_score']}")
        print(f"  预期进球: {info['expected_goals']}")
