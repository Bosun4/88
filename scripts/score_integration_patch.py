#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
比分选择引擎集成补丁
替换predict.py中的比分选择逻辑，解决"全是2-1"问题
"""

from typing import Dict, Any, List
import sys
import os

# 导入新引擎
sys.path.insert(0, os.path.dirname(__file__))
from score_selector_v2 import select_final_score_v2, MatchContext


def integrate_score_selector_v2(pred: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
    """
    在predict.py的adapt_ai_to_frontend函数中调用

    Args:
        pred: AI预测结果字典
        match_obj: 比赛数据字典

    Returns:
        修改后的pred字典
    """
    # 如果AI已经弃权，直接返回
    if pred.get("final_direction") == "abstain":
        return pred

    # 获取AI的方向和top3候选
    direction = pred.get("final_direction", "draw")
    ai_top3 = pred.get("top3", [])

    # 使用新引擎选择比分
    try:
        new_score, context_info = select_final_score_v2(match_obj, direction, ai_top3)

        # 记录原始比分
        old_score = pred.get("predicted_score", "")

        # 更新比分
        pred["predicted_score"] = new_score
        pred["score_selector_v2_used"] = True
        pred["score_selection_context"] = context_info

        # 添加审计信息
        warnings = pred.get("validation_warnings", [])
        if not isinstance(warnings, list):
            warnings = []
        warnings.append(f"score_selector_v2_applied:old={old_score},new={new_score},type={context_info['match_type']}")
        pred["validation_warnings"] = warnings

        # 更新相关字段
        h, a = map(int, new_score.split('-'))
        pred["goal_band"] = _score_goal_band(new_score)
        pred["btts"] = "yes" if h > 0 and a > 0 else "no"

        # 更新top3首位为新比分
        if isinstance(pred.get("top3"), list) and pred["top3"]:
            top3 = pred["top3"]
            if isinstance(top3[0], dict):
                top3[0]["score"] = new_score
                top3[0]["logic"] = f"score_selector_v2_{context_info['match_type']}"

    except Exception as e:
        # 如果新引擎失败，保持原比分
        warnings = pred.get("validation_warnings", [])
        if not isinstance(warnings, list):
            warnings = []
        warnings.append(f"score_selector_v2_error:{str(e)[:100]}")
        pred["validation_warnings"] = warnings

    return pred


def _score_goal_band(score: str) -> str:
    """计算进球区间"""
    try:
        h, a = map(int, score.split('-'))
        total = h + a
        if total <= 1:
            return "0-1"
        elif total <= 2:
            return "2-3"
        elif total <= 4:
            return "4-5"
        else:
            return "6+"
    except (AttributeError, TypeError, ValueError):
        return "unknown"


def patch_predict_module():
    """
    动态补丁：在predict模块中插入新的比分选择逻辑

    调用方式：
    在predict.py顶部添加：

    try:
        from score_integration_patch import patch_predict_module
        patch_predict_module()
    except ImportError:
        pass
    """
    import predict

    # 保存原始函数
    original_adapt = predict.adapt_ai_to_frontend

    def patched_adapt(ai_r: Dict[str, Any], match_obj: Dict[str, Any]) -> Dict[str, Any]:
        """带新比分选择引擎的adapt_ai_to_frontend"""
        # 调用原始函数
        pred = original_adapt(ai_r, match_obj)

        # 应用新的比分选择
        if not pred.get("is_abstain"):
            pred = integrate_score_selector_v2(pred, match_obj)

        return pred

    # 替换函数
    predict.adapt_ai_to_frontend = patched_adapt
    print("  [SCORE_SELECTOR_V2] 新比分选择引擎已激活")


if __name__ == "__main__":
    # 测试集成
    test_pred = {
        "final_direction": "home",
        "predicted_score": "2-1",  # 旧的默认值
        "top3": [
            {"score": "2-1", "prob": 0.25},
            {"score": "2-0", "prob": 0.20},
            {"score": "1-0", "prob": 0.15}
        ]
    }

    test_match = {
        "league": "德甲",
        "give_ball": "-1.5",
        "strength_diff": 0.6,
        "sp_home": 1.5,
        "sp_away": 5.0,
        "a4": 10,
        "a5": 16
    }

    result = integrate_score_selector_v2(test_pred, test_match)
    print("\n测试结果:")
    print(f"  原始比分: 2-1")
    print(f"  新比分: {result['predicted_score']}")
    print(f"  场景类型: {result['score_selection_context']['match_type']}")
    print(f"  进攻分数: {result['score_selection_context']['attack_score']}")
