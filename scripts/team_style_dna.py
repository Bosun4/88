#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
球队风格DNA数据库
Team Style DNA Database

根据历史数据和战术风格，为每支球队建立比分偏好档案
"""

from typing import Dict, List, Tuple, Any

# ============================================================================
# 核心DNA数据库
# ============================================================================

TEAM_STYLE_DNA = {
    # ===== 意甲：防守大师 =====
    "AC米兰": {
        "signature_scores": ["1-0", "2-1", "1-1", "0-1"],
        "win_preference": "1-0",  # 主场胜利首选
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "defensive_italian",
        "goal_range_home": (1, 2),
        "goal_range_away": (0, 1),
        "btts_baseline": 0.35,
        "clean_sheet_rate": 0.52,
        "big_win_rate": 0.08,  # 3+球差胜利概率
        "traits": ["单球小胜", "防守稳固", "客场保守"],
        "avoid_scores": ["4-0", "5-0", "3-3"],  # 极少出现
    },

    "国际米兰": {
        "signature_scores": ["2-0", "1-0", "2-1", "1-1"],
        "win_preference": "2-0",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "defensive_balanced",
        "goal_range_home": (1, 2),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.38,
        "clean_sheet_rate": 0.48,
        "big_win_rate": 0.12,
        "traits": ["主场强势", "零封能力强"],
        "avoid_scores": ["4-2", "3-3"],
    },

    "尤文图斯": {
        "signature_scores": ["1-0", "2-0", "0-0", "1-1"],
        "win_preference": "1-0",
        "draw_preference": "0-0",
        "loss_preference": "0-1",
        "playstyle": "ultra_defensive",
        "goal_range_home": (0, 2),
        "goal_range_away": (0, 1),
        "btts_baseline": 0.32,
        "clean_sheet_rate": 0.58,
        "big_win_rate": 0.05,
        "traits": ["闷平专家", "0-0大师", "极致防守"],
        "avoid_scores": ["4-1", "3-2", "4-0"],
    },

    "亚特兰大": {
        "signature_scores": ["2-1", "3-2", "2-2", "3-1"],
        "win_preference": "2-1",
        "draw_preference": "2-2",
        "loss_preference": "1-2",
        "playstyle": "attacking_italian",  # 意甲异类
        "goal_range_home": (2, 4),
        "goal_range_away": (1, 3),
        "btts_baseline": 0.72,
        "clean_sheet_rate": 0.18,
        "big_win_rate": 0.25,
        "traits": ["意甲进攻狂人", "高BTTS", "客场不怂"],
        "avoid_scores": ["0-0", "1-0"],
    },

    "那不勒斯": {
        "signature_scores": ["2-1", "3-0", "1-0", "2-0"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "balanced_attacking",
        "goal_range_home": (1, 3),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.45,
        "clean_sheet_rate": 0.42,
        "big_win_rate": 0.18,
        "traits": ["主场犀利", "状态波动大"],
        "avoid_scores": ["3-3"],
    },

    # ===== 德甲：进攻至上 =====
    "拜仁慕尼黑": {
        "signature_scores": ["3-1", "4-1", "5-0", "3-0", "4-0"],
        "win_preference": "3-1",
        "draw_preference": "2-2",
        "loss_preference": "1-2",
        "playstyle": "ultra_attacking",
        "goal_range_home": (3, 6),
        "goal_range_away": (2, 4),
        "btts_baseline": 0.55,
        "clean_sheet_rate": 0.38,
        "big_win_rate": 0.65,
        "traits": ["主场屠杀", "大比分常客", "碾压弱旅"],
        "avoid_scores": ["0-0", "1-0", "0-1"],
    },

    "多特蒙德": {
        "signature_scores": ["3-2", "2-1", "4-2", "2-2"],
        "win_preference": "3-2",
        "draw_preference": "2-2",
        "loss_preference": "1-2",
        "playstyle": "high_scoring",
        "goal_range_home": (2, 4),
        "goal_range_away": (1, 3),
        "btts_baseline": 0.78,
        "clean_sheet_rate": 0.15,
        "big_win_rate": 0.32,
        "traits": ["大球专家", "极高BTTS", "防守漏洞"],
        "avoid_scores": ["0-0", "1-0"],
    },

    "莱比锡": {
        "signature_scores": ["2-1", "3-1", "2-0", "1-1"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "1-2",
        "playstyle": "balanced_modern",
        "goal_range_home": (1, 3),
        "goal_range_away": (1, 2),
        "btts_baseline": 0.62,
        "clean_sheet_rate": 0.28,
        "big_win_rate": 0.22,
        "traits": ["青年军风格", "攻守均衡"],
        "avoid_scores": ["5-0", "0-0"],
    },

    # ===== 英超：均衡战术 =====
    "曼城": {
        "signature_scores": ["3-0", "4-0", "2-0", "3-1", "5-0"],
        "win_preference": "3-0",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "possession_domination",
        "goal_range_home": (2, 5),
        "goal_range_away": (1, 3),
        "btts_baseline": 0.42,
        "clean_sheet_rate": 0.58,
        "big_win_rate": 0.72,
        "traits": ["控球压制", "主场碾压", "零封+大胜"],
        "avoid_scores": ["2-2", "3-3"],
    },

    "利物浦": {
        "signature_scores": ["2-1", "3-1", "4-0", "2-0"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "high_press_attack",
        "goal_range_home": (2, 4),
        "goal_range_away": (1, 3),
        "btts_baseline": 0.58,
        "clean_sheet_rate": 0.42,
        "big_win_rate": 0.48,
        "traits": ["高位逼抢", "快速反击"],
        "avoid_scores": ["0-0"],
    },

    "阿森纳": {
        "signature_scores": ["2-0", "1-0", "2-1", "3-1"],
        "win_preference": "2-0",
        "draw_preference": "0-0",
        "loss_preference": "0-1",
        "playstyle": "defensive_counter",
        "goal_range_home": (1, 2),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.38,
        "clean_sheet_rate": 0.52,
        "big_win_rate": 0.18,
        "traits": ["稳固防守", "关键场次保守"],
        "avoid_scores": ["4-2", "3-3"],
    },

    "曼联": {
        "signature_scores": ["2-1", "1-0", "1-1", "0-0"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "inconsistent",
        "goal_range_home": (0, 2),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.48,
        "clean_sheet_rate": 0.32,
        "big_win_rate": 0.12,
        "traits": ["状态飘忽", "低比分为主"],
        "avoid_scores": ["4-0", "5-0"],
    },

    # ===== 西甲：技术流 =====
    "巴塞罗那": {
        "signature_scores": ["2-0", "3-0", "2-1", "1-0"],
        "win_preference": "2-0",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "possession_control",
        "goal_range_home": (2, 3),
        "goal_range_away": (1, 2),
        "btts_baseline": 0.38,
        "clean_sheet_rate": 0.55,
        "big_win_rate": 0.35,
        "traits": ["控球至上", "主场强势"],
        "avoid_scores": ["3-3", "4-2"],
    },

    "皇家马德里": {
        "signature_scores": ["2-1", "3-1", "2-0", "1-0"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "1-2",
        "playstyle": "counter_attack",
        "goal_range_home": (1, 3),
        "goal_range_away": (1, 2),
        "btts_baseline": 0.52,
        "clean_sheet_rate": 0.42,
        "big_win_rate": 0.28,
        "traits": ["反击犀利", "关键球能力强"],
        "avoid_scores": ["5-0", "0-0"],
    },

    "马德里竞技": {
        "signature_scores": ["1-0", "2-0", "0-0", "1-1"],
        "win_preference": "1-0",
        "draw_preference": "0-0",
        "loss_preference": "0-1",
        "playstyle": "ultra_defensive",
        "goal_range_home": (0, 2),
        "goal_range_away": (0, 1),
        "btts_baseline": 0.28,
        "clean_sheet_rate": 0.68,
        "big_win_rate": 0.05,
        "traits": ["西蒙尼式防守", "0-0专家", "极低BTTS"],
        "avoid_scores": ["4-1", "3-2", "4-0"],
    },

    # ===== 法甲：低比分联赛 =====
    "巴黎圣日耳曼": {
        "signature_scores": ["2-0", "3-0", "1-0", "2-1"],
        "win_preference": "2-0",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "star_domination",
        "goal_range_home": (2, 3),
        "goal_range_away": (1, 2),
        "btts_baseline": 0.42,
        "clean_sheet_rate": 0.52,
        "big_win_rate": 0.45,
        "traits": ["主场碾压", "客场谨慎"],
        "avoid_scores": ["3-3"],
    },

    # ===== 葡超：主场霸主 =====
    "本菲卡": {
        "signature_scores": ["4-0", "3-0", "5-0", "3-1"],
        "win_preference": "4-0",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "home_fortress",
        "goal_range_home": (3, 5),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.35,
        "clean_sheet_rate": 0.62,
        "big_win_rate": 0.78,
        "traits": ["主场屠杀", "客场弱化"],
        "avoid_scores": ["1-1", "2-2"],
    },

    "波尔图": {
        "signature_scores": ["3-0", "2-0", "3-1", "1-0"],
        "win_preference": "3-0",
        "draw_preference": "0-0",
        "loss_preference": "0-1",
        "playstyle": "home_fortress",
        "goal_range_home": (2, 3),
        "goal_range_away": (0, 2),
        "btts_baseline": 0.38,
        "clean_sheet_rate": 0.58,
        "big_win_rate": 0.65,
        "traits": ["主场强势", "零封能力强"],
        "avoid_scores": ["3-3", "4-2"],
    },
}


# ============================================================================
# 联赛DNA：整体风格特征
# ============================================================================

LEAGUE_DNA = {
    "英超": {
        "avg_goals": 2.8,
        "btts_rate": 0.52,
        "big_score_rate": 0.18,
        "zero_zero_rate": 0.08,
        "traits": ["攻守均衡", "身体对抗", "节奏快"],
    },
    "德甲": {
        "avg_goals": 3.1,
        "btts_rate": 0.65,
        "big_score_rate": 0.28,
        "zero_zero_rate": 0.05,
        "traits": ["进攻至上", "大球天堂", "高BTTS"],
    },
    "意甲": {
        "avg_goals": 2.4,
        "btts_rate": 0.48,
        "big_score_rate": 0.12,
        "zero_zero_rate": 0.12,
        "traits": ["防守大师", "低比分", "0-0常见"],
    },
    "西甲": {
        "avg_goals": 2.6,
        "btts_rate": 0.50,
        "big_score_rate": 0.15,
        "zero_zero_rate": 0.10,
        "traits": ["技术流", "控球为主"],
    },
    "法甲": {
        "avg_goals": 2.5,
        "btts_rate": 0.48,
        "big_score_rate": 0.14,
        "zero_zero_rate": 0.11,
        "traits": ["低比分", "PSG独大"],
    },
    "葡超": {
        "avg_goals": 2.7,
        "btts_rate": 0.52,
        "big_score_rate": 0.32,
        "zero_zero_rate": 0.08,
        "traits": ["主场优势大", "三强碾压"],
    },
}


# ============================================================================
# DNA查询和匹配函数
# ============================================================================

def get_team_dna(team_name: str) -> Dict[str, Any]:
    """
    获取球队DNA

    Args:
        team_name: 球队名称

    Returns:
        球队DNA字典，如果未找到返回默认DNA
    """
    # 直接匹配
    if team_name in TEAM_STYLE_DNA:
        return TEAM_STYLE_DNA[team_name]

    # 模糊匹配（部分名称）
    for key in TEAM_STYLE_DNA:
        if team_name in key or key in team_name:
            return TEAM_STYLE_DNA[key]

    # 返回默认DNA
    return {
        "signature_scores": ["2-1", "1-0", "1-1"],
        "win_preference": "2-1",
        "draw_preference": "1-1",
        "loss_preference": "0-1",
        "playstyle": "unknown",
        "goal_range_home": (1, 2),
        "goal_range_away": (0, 1),
        "btts_baseline": 0.48,
        "clean_sheet_rate": 0.35,
        "big_win_rate": 0.15,
        "traits": ["未知风格"],
        "avoid_scores": [],
    }


def match_dna_score(team_dna: Dict[str, Any], direction: str, is_home: bool) -> str:
    """
    根据DNA和方向选择最匹配的比分

    Args:
        team_dna: 球队DNA
        direction: 方向（home/draw/away）
        is_home: 是否主场

    Returns:
        推荐比分
    """
    if direction == "home":
        return team_dna["win_preference"]
    elif direction == "draw":
        return team_dna["draw_preference"]
    else:
        return team_dna["loss_preference"]


def calculate_dna_confidence(home_team: str, away_team: str, predicted_score: str) -> float:
    """
    计算比分与球队DNA的匹配度

    Args:
        home_team: 主队名称
        away_team: 客队名称
        predicted_score: 预测比分

    Returns:
        匹配度（0-1）
    """
    home_dna = get_team_dna(home_team)
    away_dna = get_team_dna(away_team)

    # 检查比分是否在主队的招牌比分中
    home_match = predicted_score in home_dna["signature_scores"]

    # 检查比分是否在主队的避免比分中
    home_avoid = predicted_score in home_dna.get("avoid_scores", [])

    # 计算匹配度
    if home_avoid:
        return 0.1  # 极低匹配度
    elif home_match:
        return 0.9  # 高匹配度
    else:
        return 0.5  # 中等匹配度


def get_league_dna(league_name: str) -> Dict[str, Any]:
    """
    获取联赛DNA

    Args:
        league_name: 联赛名称

    Returns:
        联赛DNA字典
    """
    for key in LEAGUE_DNA:
        if key in league_name or league_name in key:
            return LEAGUE_DNA[key]

    # 返回默认
    return {
        "avg_goals": 2.6,
        "btts_rate": 0.50,
        "big_score_rate": 0.15,
        "zero_zero_rate": 0.09,
        "traits": ["未知联赛"],
    }


def analyze_match_dna(home_team: str, away_team: str, league: str) -> Dict[str, Any]:
    """
    综合分析比赛的DNA特征

    Args:
        home_team: 主队
        away_team: 客队
        league: 联赛

    Returns:
        DNA分析报告
    """
    home_dna = get_team_dna(home_team)
    away_dna = get_team_dna(away_team)
    league_dna = get_league_dna(league)

    return {
        "home_dna": home_dna,
        "away_dna": away_dna,
        "league_dna": league_dna,
        "predicted_btts": (home_dna["btts_baseline"] + away_dna["btts_baseline"]) / 2,
        "predicted_goals": league_dna["avg_goals"],
        "predicted_total_goals": league_dna["avg_goals"],
        "big_win_probability": home_dna["big_win_rate"],
        "zero_zero_probability": league_dna["zero_zero_rate"] *
                                (1 - home_dna["btts_baseline"]) *
                                (1 - away_dna["btts_baseline"]),
        "style_clash": home_dna["playstyle"] != away_dna["playstyle"],
        "recommendations": {
            "home_win": home_dna["win_preference"],
            "draw": home_dna["draw_preference"],
            "away_win": away_dna["win_preference"][::-1],  # 反转比分
        }
    }


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    # 测试AC米兰DNA
    print("=== AC米兰DNA ===")
    milan_dna = get_team_dna("AC米兰")
    print(f"招牌比分: {milan_dna['signature_scores']}")
    print(f"主场胜利首选: {milan_dna['win_preference']}")
    print(f"风格: {milan_dna['playstyle']}")
    print(f"BTTS基线: {milan_dna['btts_baseline']}")

    # 测试拜仁DNA
    print("\n=== 拜仁慕尼黑DNA ===")
    bayern_dna = get_team_dna("拜仁慕尼黑")
    print(f"招牌比分: {bayern_dna['signature_scores']}")
    print(f"主场胜利首选: {bayern_dna['win_preference']}")
    print(f"大胜率: {bayern_dna['big_win_rate']}")

    # 测试比赛DNA分析
    print("\n=== AC米兰 vs 卡利亚里 ===")
    match_analysis = analyze_match_dna("AC米兰", "卡利亚里", "意甲")
    print(f"预测BTTS: {match_analysis['predicted_btts']:.2f}")
    print(f"推荐比分（主胜）: {match_analysis['recommendations']['home_win']}")
    print(f"0-0概率: {match_analysis['zero_zero_probability']:.2%}")
