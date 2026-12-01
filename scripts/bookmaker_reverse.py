#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
赔率逆向分析引擎
Bookmaker Odds Reverse Engineering Engine

解码庄家定盘逻辑，识别诱盘、封盘、水位异常信号
"""

from typing import Dict, List, Tuple, Any, Optional
import warnings


# ============================================================================
# 核心逻辑：庄家不是慈善家
# ============================================================================

class BookmakerAnalyzer:
    """
    庄家赔率逆向分析器

    核心理念：
    1. 赔率不是概率，是庄家的定价策略
    2. 异常赔率往往暗示真实概率
    3. 水位变化比静态赔率更重要
    """

    # 赔率阈值
    ZERO_ZERO_HIGH_ODDS = 9.0      # 0-0高赔陷阱线
    HOME_LOW_ODDS = 1.35           # 主胜低赔警戒线
    DRAW_LOW_ODDS = 3.0            # 平局低赔诱盘线
    BIG_GOAL_HIGH_ODDS = 2.0       # 大球高赔线

    # 投注分布异常阈值
    BETTING_DEVIATION = 15.0       # 投注分布与赔率偏离阈值(%)

    def __init__(self):
        self.warnings = []
        self.signals = {}

    def analyze(self, odds_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        综合分析赔率数据

        Args:
            odds_data: 赔率数据字典
            {
                "home": 1.35,
                "draw": 5.2,
                "away": 8.0,
                "scores": {
                    "0-0": 15.0,
                    "1-0": 6.5,
                    "2-1": 7.0,
                    ...
                },
                "over_2.5": 1.85,
                "under_2.5": 1.95,
                "btts_yes": 1.75,
                "btts_no": 2.05,
                "asian_handicap": -1.5,
                "ah_odds": [1.95, 1.85],
                "movement": {  # 赔率变化
                    "home": [1.45, 1.38, 1.35],
                    "draw": [5.5, 5.3, 5.2],
                    "away": [7.5, 7.8, 8.0],
                },
                "betting_distribution": {  # 投注分布
                    "home": 0.42,
                    "draw": 0.28,
                    "away": 0.30,
                }
            }

        Returns:
            分析结果字典
        """
        result = {
            "bookmaker_intent": self._analyze_intent(odds_data),
            "trap_signals": self._detect_traps(odds_data),
            "value_bets": self._find_value(odds_data),
            "odds_movement": self._analyze_movement(odds_data),
            "risk_level": "low",
            "confidence_adjustment": 0.0,
            "recommendations": [],
            "warnings": []
        }

        # 计算综合风险等级
        result["risk_level"] = self._calculate_risk_level(result)

        # 信心度调整
        result["confidence_adjustment"] = self._calculate_confidence_adjustment(result)

        return result

    def _analyze_intent(self, odds_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析庄家意图

        核心思路：
        - 赔率过低 = 诱导买入
        - 赔率过高 = 封盘防守
        - 水位异动 = 主动调控
        """
        intent = {
            "primary_direction": None,
            "lure_direction": None,  # 诱盘方向
            "protect_direction": None,  # 封盘方向
            "confidence": "medium"
        }

        home = odds_data.get("home", 0)
        draw = odds_data.get("draw", 0)
        away = odds_data.get("away", 0)

        if home == 0 or draw == 0 or away == 0:
            return intent

        # 场景1：主胜赔率极低（<1.35）
        if home < self.HOME_LOW_ODDS:
            intent["lure_direction"] = "home"
            intent["primary_direction"] = "draw_or_away"  # 真实可能平或客胜
            intent["confidence"] = "high"
            self.warnings.append("⚠️ 主胜赔率过低，警惕冷门")

        # 场景2：平局赔率过低（<3.0）
        elif draw < self.DRAW_LOW_ODDS:
            intent["lure_direction"] = "draw"
            intent["primary_direction"] = "home_or_away"
            intent["confidence"] = "medium"
            self.warnings.append("⚠️ 平局赔率偏低，可能诱盘")

        # 场景3：客胜赔率突然升高
        movement = odds_data.get("movement", {})
        away_movement = movement.get("away", [])
        if len(away_movement) >= 2:
            if away_movement[-1] > away_movement[0] * 1.1:  # 上涨10%+
                intent["protect_direction"] = "away"
                intent["primary_direction"] = "away"
                self.warnings.append("🔺 客胜赔率上涨，庄家在防守")

        return intent

    def _detect_traps(self, odds_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        识别赔率陷阱

        陷阱类型：
        1. 0-0高赔陷阱
        2. 大球诱盘
        3. 低赔冷门
        4. 水位倒挂
        """
        traps = []

        # 陷阱1：0-0高赔陷阱
        scores = odds_data.get("scores", {})
        zero_zero_odds = scores.get("0-0", 0)
        if zero_zero_odds >= self.ZERO_ZERO_HIGH_ODDS:
            traps.append({
                "type": "zero_zero_trap",
                "odds": zero_zero_odds,
                "severity": "high",
                "description": f"0-0赔率{zero_zero_odds}倍，庄家暗示真实概率高于市场预期",
                "action": "考虑小比分/0-0选项"
            })

        # 陷阱2：大球诱盘
        over_odds = odds_data.get("over_2.5", 0)
        if over_odds > self.BIG_GOAL_HIGH_ODDS:
            traps.append({
                "type": "big_goal_lure",
                "odds": over_odds,
                "severity": "medium",
                "description": f"大球赔率{over_odds}，可能诱导买大球",
                "action": "谨慎对待大球预测"
            })

        # 陷阱3：投注分布与赔率背离
        betting_dist = odds_data.get("betting_distribution", {})
        if betting_dist:
            home_bet_pct = betting_dist.get("home", 0) * 100
            home_odds = odds_data.get("home", 0)

            # 计算隐含概率
            if home_odds > 0:
                implied_prob = (1 / home_odds) * 100
                deviation = abs(home_bet_pct - implied_prob)

                if deviation > self.BETTING_DEVIATION:
                    traps.append({
                        "type": "betting_deviation",
                        "deviation": deviation,
                        "severity": "high",
                        "description": f"投注分布{home_bet_pct:.0f}%，但隐含概率{implied_prob:.0f}%，偏离{deviation:.0f}%",
                        "action": "庄家主动调控赔率，真实概率可能与市场相反"
                    })

        # 陷阱4：亚盘水位异常
        ah_odds = odds_data.get("ah_odds", [])
        if len(ah_odds) == 2:
            upper, lower = ah_odds
            if upper > 2.0 or lower > 2.0:  # 水位过高
                traps.append({
                    "type": "asian_handicap_abnormal",
                    "odds": ah_odds,
                    "severity": "medium",
                    "description": f"亚盘水位异常：{upper}/{lower}",
                    "action": "盘口可能不稳，谨慎对待"
                })

        return traps

    def _find_value(self, odds_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        寻找价值投注点

        价值 = 真实概率 > 隐含概率
        """
        value_bets = []

        # 价值点1：0-0高赔但防守对决
        scores = odds_data.get("scores", {})
        zero_zero_odds = scores.get("0-0", 0)
        btts_no_odds = odds_data.get("btts_no", 0)

        if zero_zero_odds >= 10.0 and btts_no_odds < 2.0:
            value_bets.append({
                "option": "0-0",
                "odds": zero_zero_odds,
                "reason": "防守对决+0-0高赔，实际概率可能被低估",
                "confidence": "medium"
            })

        # 价值点2：小球低赔但历史小球率高
        under_odds = odds_data.get("under_2.5", 0)
        if 1.5 < under_odds < 1.8:  # 小球略有价值
            value_bets.append({
                "option": "under_2.5",
                "odds": under_odds,
                "reason": "小球赔率合理区间，可配合联赛/球队风格",
                "confidence": "low"
            })

        return value_bets

    def _analyze_movement(self, odds_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析赔率变化趋势

        核心：
        - 主动降赔 = 庄家防守（真实热门）
        - 被动降赔 = 投注推动（假热门）
        """
        movement = odds_data.get("movement", {})
        betting_dist = odds_data.get("betting_distribution", {})

        analysis = {
            "home_trend": "stable",
            "draw_trend": "stable",
            "away_trend": "stable",
            "is_active_control": False,  # 是否主动调控
            "hot_direction": None,
        }

        # 分析主胜趋势
        home_movement = movement.get("home", [])
        if len(home_movement) >= 3:
            initial = home_movement[0]
            current = home_movement[-1]

            if current < initial * 0.95:  # 下降5%+
                analysis["home_trend"] = "dropping"

                # 判断是主动还是被动
                home_bet_pct = betting_dist.get("home", 0.5)
                if home_bet_pct < 0.5:  # 投注不足50%但赔率降
                    analysis["is_active_control"] = True
                    analysis["hot_direction"] = "home"
                    self.warnings.append("🚨 庄家主动降低主胜赔率，真实热门")

            elif current > initial * 1.05:  # 上升5%+
                analysis["home_trend"] = "rising"
                analysis["hot_direction"] = "draw_or_away"

        return analysis

    def _calculate_risk_level(self, analysis: Dict[str, Any]) -> str:
        """
        计算综合风险等级

        low: 赔率正常，无异常信号
        medium: 存在轻微陷阱
        high: 多重陷阱，高度警惕
        """
        traps = analysis.get("trap_signals", [])
        intent = analysis.get("bookmaker_intent", {})

        if len(traps) >= 3:
            return "high"
        elif len(traps) >= 1 or intent.get("confidence") == "high":
            return "medium"
        else:
            return "low"

    def _calculate_confidence_adjustment(self, analysis: Dict[str, Any]) -> float:
        """
        计算AI信心度调整值

        范围：-0.3 到 +0.2
        - 负值：降低信心（存在陷阱）
        - 正值：提升信心（价值投注）
        """
        adjustment = 0.0

        # 陷阱惩罚
        traps = analysis.get("trap_signals", [])
        for trap in traps:
            if trap["severity"] == "high":
                adjustment -= 0.15
            elif trap["severity"] == "medium":
                adjustment -= 0.08

        # 价值投注奖励
        value_bets = analysis.get("value_bets", [])
        for bet in value_bets:
            if bet["confidence"] == "high":
                adjustment += 0.1
            elif bet["confidence"] == "medium":
                adjustment += 0.05

        # 限制范围
        return max(-0.3, min(0.2, adjustment))


def reverse_engineer_odds(match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    赔率逆向工程主函数

    Args:
        match_obj: 比赛数据对象

    Returns:
        庄家分析报告
    """
    # 构建赔率数据
    odds_data = {
        "home": match_obj.get("sp_home", 0),
        "draw": match_obj.get("sp_draw", 0),
        "away": match_obj.get("sp_away", 0),
        "scores": {
            "0-0": match_obj.get("sp_0_0") or 0,
            "1-0": match_obj.get("sp_1_0", 7.0),
            "2-0": match_obj.get("sp_2_0", 9.0),
            "2-1": match_obj.get("sp_2_1", 8.5),
            "1-1": match_obj.get("sp_1_1", 6.5),
            "0-1": match_obj.get("sp_0_1", 12.0),
            "0-2": match_obj.get("sp_0_2", 18.0),
            "1-2": match_obj.get("sp_1_2", 15.0),
        },
        "over_2.5": match_obj.get("sp_over", 1.85),
        "under_2.5": match_obj.get("sp_under", 1.95),
        "btts_yes": match_obj.get("sp_btts_yes", 1.75),
        "btts_no": match_obj.get("sp_btts_no", 2.05),
        "asian_handicap": float(match_obj.get("give_ball", 0)),
        "movement": match_obj.get("odds_movement", {}),
        "betting_distribution": match_obj.get("betting_dist", {}),
    }

    analyzer = BookmakerAnalyzer()
    return analyzer.analyze(odds_data)


def apply_bookmaker_adjustment(
    pred: Dict[str, Any],
    bookmaker_analysis: Dict[str, Any]
) -> Dict[str, Any]:
    """
    将庄家分析结果应用到预测中

    Args:
        pred: 原始预测结果
        bookmaker_analysis: 庄家分析结果

    Returns:
        调整后的预测结果
    """
    # 调整信心度
    original_confidence = pred.get("confidence", 0.7)
    adjustment = bookmaker_analysis.get("confidence_adjustment", 0.0)
    if adjustment:
        # The prediction adapter stores percentage points, standalone callers use fractions.
        percent_scale = "confidence_meaning" in pred or original_confidence > 1
        scale = 100 if percent_scale else 1
        adjusted = max(0.3, min(0.95, original_confidence / scale + adjustment))
        pred["confidence"] = round(adjusted * 100) if percent_scale else adjusted

    # 添加庄家分析信息
    pred["bookmaker_analysis"] = {
        "risk_level": bookmaker_analysis["risk_level"],
        "trap_signals": len(bookmaker_analysis["trap_signals"]),
        "intent": bookmaker_analysis["bookmaker_intent"]["primary_direction"],
        "warnings": bookmaker_analysis.get("warnings", []),
    }

    # 如果存在高风险陷阱，降级推荐等级
    if bookmaker_analysis["risk_level"] == "high":
        current_grade = pred.get("recommendation_grade", "B")
        grade_map = {"S": "A", "A": "B", "B": "C", "C": "D"}
        pred["recommendation_grade"] = grade_map.get(current_grade, "C")
        pred["grade_reason"] = "庄家多重陷阱，降级处理"

    # 记录审计信息
    warnings = pred.get("validation_warnings", [])
    if not isinstance(warnings, list):
        warnings = []
    warnings.append(
        f"bookmaker_reverse:risk={bookmaker_analysis['risk_level']}|"
        f"traps={len(bookmaker_analysis['trap_signals'])}|"
        f"conf_adj={adjustment:+.2f}"
    )
    pred["validation_warnings"] = warnings

    return pred


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    # 测试场景1：0-0高赔陷阱
    print("=== 场景1：西班牙人 vs 赫塔费（实际0-0）===")
    match1 = {
        "sp_home": 2.1,
        "sp_draw": 3.2,
        "sp_away": 3.5,
        "sp_0_0": 11.0,  # 0-0高赔
        "sp_under": 1.75,
        "sp_btts_no": 1.90,
    }
    result1 = reverse_engineer_odds(match1)
    print(f"风险等级: {result1['risk_level']}")
    print(f"陷阱数量: {len(result1['trap_signals'])}")
    for trap in result1['trap_signals']:
        print(f"  - {trap['type']}: {trap['description']}")

    # 测试场景2：主胜低赔冷门
    print("\n=== 场景2：曼城 vs 保级队（低赔警惕）===")
    match2 = {
        "sp_home": 1.28,  # 极低赔
        "sp_draw": 6.5,
        "sp_away": 11.0,
        "sp_0_0": 15.0,
        "odds_movement": {
            "home": [1.35, 1.32, 1.28],  # 持续降低
            "draw": [6.0, 6.3, 6.5],
        },
        "betting_dist": {
            "home": 0.38,  # 投注不足40%
            "draw": 0.32,
            "away": 0.30,
        }
    }
    result2 = reverse_engineer_odds(match2)
    print(f"风险等级: {result2['risk_level']}")
    print(f"庄家意图: {result2['bookmaker_intent']}")
    print(f"信心调整: {result2['confidence_adjustment']:+.2f}")
    for warning in result2.get('warnings', []):
        print(f"  ⚠️  {warning}")

    # 测试场景3：本菲卡主场碾压
    print("\n=== 场景3：本菲卡 vs 弱旅（实际4-0）===")
    match3 = {
        "sp_home": 1.15,
        "sp_draw": 7.0,
        "sp_away": 15.0,
        "sp_4_0": 12.0,
        "sp_3_0": 8.5,
        "sp_over": 1.65,
    }
    result3 = reverse_engineer_odds(match3)
    print(f"风险等级: {result3['risk_level']}")
    print(f"价值投注: {result3['value_bets']}")
