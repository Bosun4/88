#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v27系统集成测试
Test V27 System Integration

测试所有新模块的集成效果：
1. 比分选择引擎v2
2. 球队风格DNA
3. 庄家赔率逆向分析
4. 顶级前端数据生成
"""

import sys
import os

# 添加scripts目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from score_selector_v2 import select_final_score_v2, MatchContext
from team_style_dna import analyze_match_dna, calculate_dna_confidence, TEAM_STYLE_DNA
from bookmaker_reverse import reverse_engineer_odds, apply_bookmaker_adjustment
from elite_frontend import generate_elite_frontend_data


def test_scenario_1_milan_crushing():
    """
    场景1：AC米兰主场碾压弱旅
    预期：3-0, 4-0, 3-1等大胜比分
    """
    print("=" * 60)
    print("场景1：AC米兰 vs 卡利亚里（碾压场景）")
    print("=" * 60)

    # 构建比赛上下文
    context = MatchContext(
        league="意甲",
        home_team="AC米兰",
        away_team="卡利亚里",
        home_rank=2,
        away_rank=17,
        sp_home=1.25,
        sp_draw=6.5,
        sp_away=12.0,
        give_ball=-1.5,
        btts_rate=0.35,
        recent_avg_goals=2.8
    )

    # AI推荐的候选比分（旧系统可能全是2-1）
    ai_candidates = [
        {"score": "2-1", "probability": 0.35, "logic": "ai"},
        {"score": "1-0", "probability": 0.25, "logic": "ai"},
        {"score": "2-0", "probability": 0.20, "logic": "ai"},
    ]

    # 执行比分选择
    result = select_final_score_v2(context, ai_candidates)

    print(f"\n✅ 最终比分: {result['final_score']}")
    print(f"   场景类型: {result['match_type']}")
    print(f"   逻辑: {result['logic']}")
    print(f"   Top3候选:")
    for idx, cand in enumerate(result['top3_candidates'][:3], 1):
        print(f"      {idx}. {cand['score']} ({cand['probability']:.1%}) - {cand['source']}")

    # 验证
    assert result['final_score'] in ['3-0', '4-0', '3-1', '4-1'], \
        f"碾压场景应该输出大胜比分，实际: {result['final_score']}"

    print("\n✅ 场景1测试通过\n")


def test_scenario_2_defensive_battle():
    """
    场景2：防守大战
    预期：0-0, 1-0, 0-1等小比分
    """
    print("=" * 60)
    print("场景2：马德里竞技 vs 赫塔费（防守大战）")
    print("=" * 60)

    context = MatchContext(
        league="西甲",
        home_team="马德里竞技",
        away_team="赫塔费",
        home_rank=4,
        away_rank=12,
        sp_home=1.65,
        sp_draw=3.5,
        sp_away=5.5,
        give_ball=-0.75,
        btts_rate=0.28,  # 低BTTS
        recent_avg_goals=1.3  # 低进球
    )

    ai_candidates = [
        {"score": "2-1", "probability": 0.30, "logic": "ai"},
        {"score": "1-0", "probability": 0.25, "logic": "ai"},
        {"score": "1-1", "probability": 0.20, "logic": "ai"},
    ]

    result = select_final_score_v2(context, ai_candidates)

    print(f"\n✅ 最终比分: {result['final_score']}")
    print(f"   场景类型: {result['match_type']}")
    print(f"   逻辑: {result['logic']}")

    # 验证
    h, a = map(int, result['final_score'].split('-'))
    total_goals = h + a
    assert total_goals <= 2, f"防守大战应该是小比分，实际进球: {total_goals}"

    print("\n✅ 场景2测试通过\n")


def test_scenario_3_big_goal_fest():
    """
    场景3：进球大战
    预期：2-2, 3-2, 2-3等高比分
    """
    print("=" * 60)
    print("场景3：多特蒙德 vs 勒沃库森（进球大战）")
    print("=" * 60)

    context = MatchContext(
        league="德甲",
        home_team="多特蒙德",
        away_team="勒沃库森",
        home_rank=5,
        away_rank=3,
        sp_home=2.4,
        sp_draw=3.6,
        sp_away=2.9,
        give_ball=0.0,
        btts_rate=0.72,  # 高BTTS
        recent_avg_goals=3.5  # 高进球
    )

    ai_candidates = [
        {"score": "2-1", "probability": 0.28, "logic": "ai"},
        {"score": "1-1", "probability": 0.22, "logic": "ai"},
        {"score": "2-2", "probability": 0.18, "logic": "ai"},
    ]

    result = select_final_score_v2(context, ai_candidates)

    print(f"\n✅ 最终比分: {result['final_score']}")
    print(f"   场景类型: {result['match_type']}")
    print(f"   逻辑: {result['logic']}")

    # 验证
    h, a = map(int, result['final_score'].split('-'))
    total_goals = h + a
    assert total_goals >= 3, f"进球大战应该是高比分，实际进球: {total_goals}"

    print("\n✅ 场景3测试通过\n")


def test_team_dna_analysis():
    """测试球队DNA分析"""
    print("=" * 60)
    print("测试：球队DNA分析")
    print("=" * 60)

    # 测试AC米兰 vs 卡利亚里
    result = analyze_match_dna("AC米兰", "卡利亚里", "意甲")

    assert result["predicted_total_goals"] == result["predicted_goals"]
    print(f"\nAC米兰风格: {result['home_dna']['playstyle']}")
    print(f"  招牌比分: {result['home_dna']['signature_scores']}")
    print(f"  BTTS基线: {result['home_dna']['btts_baseline']:.0f}%")

    print(f"\n卡利亚里风格: {result['away_dna']['playstyle']}")
    print(f"  招牌比分: {result['away_dna']['signature_scores']}")

    print(f"\n对决预测:")
    assert result["predicted_btts"] is None
    print(f"  预期总进球: {result['predicted_total_goals']:.1f}")
    print(f"  风格优势: {result['style_clash']}")

    # 测试比分匹配度
    confidence_1_0 = calculate_dna_confidence("AC米兰", "卡利亚里", "1-0")
    confidence_3_0 = calculate_dna_confidence("AC米兰", "卡利亚里", "3-0")

    print(f"\n比分DNA匹配度:")
    print(f"  1-0: {confidence_1_0:.1%} {'✓' if confidence_1_0 > 0.7 else ''}")
    print(f"  3-0: {confidence_3_0:.1%} {'✓' if confidence_3_0 > 0.7 else ''}")

    print("\n✅ DNA分析测试通过\n")


def test_bookmaker_reverse():
    """测试庄家赔率逆向分析"""
    print("=" * 60)
    print("测试：庄家赔率逆向分析")
    print("=" * 60)

    # 场景：主胜低赔陷阱
    match_obj = {
        "sp_home": 1.28,  # 极低赔
        "sp_draw": 6.5,
        "sp_away": 11.0,
        "sp_0_0": 15.0,
        "sp_1_0": 7.0,
        "sp_2_1": 8.5,
        "odds_movement": {
            "home": [1.35, 1.32, 1.28],  # 持续降低
        },
        "betting_dist": {
            "home": 0.38,  # 投注不足40%
            "draw": 0.32,
            "away": 0.30,
        }
    }

    result = reverse_engineer_odds(match_obj)

    print(f"\n风险等级: {result['risk_level']}")
    print(f"陷阱数量: {len(result['trap_signals'])}")

    if result['trap_signals']:
        print(f"\n检测到的陷阱:")
        for trap in result['trap_signals']:
            print(f"  🚨 {trap['type']}: {trap['description']}")

    print(f"\n庄家意图: {result['bookmaker_intent']['primary_direction'] or '未知'}")
    print(f"信心调整: {result['confidence_adjustment']:+.2f}")

    # 应用到预测
    pred = {
        "confidence": 0.85,
        "recommendation_grade": "A",
        "predicted_score": "2-0",
    }

    pred = apply_bookmaker_adjustment(pred, result)

    print(f"\n调整后:")
    print(f"  信心度: {pred['confidence']:.2f}")
    print(f"  推荐等级: {pred['recommendation_grade']}")

    print("\n✅ 庄家逆向分析测试通过\n")


def test_elite_frontend():
    """测试顶级前端数据生成"""
    print("=" * 60)
    print("测试：顶级前端数据生成")
    print("=" * 60)

    pred = {
        "confidence": 0.85,
        "final_direction": "home",
        "predicted_score": "1-0",
        "recommendation_grade": "A",
        "top3": [
            {"score": "1-0", "probability": 0.38, "logic": "dna_match"},
            {"score": "2-1", "probability": 0.22, "logic": "ai_primary"},
            {"score": "2-0", "probability": 0.15, "logic": "handicap"},
        ],
        "bookmaker_analysis": {
            "risk_level": "medium",
            "trap_signals": 1,
            "warnings": ["主胜赔率偏低"],
        }
    }

    match_obj = {
        "home_team": "AC米兰",
        "away_team": "卡利亚里",
        "league": "意甲",
        "sp_home": 1.35,
        "sp_draw": 5.2,
        "sp_away": 8.0,
    }

    result = generate_elite_frontend_data(pred, match_obj)

    print(f"\n前端数据结构:")
    print(f"  推荐卡片: {result['recommendation_card']['grade']} - {result['recommendation_card']['predicted_score']}")
    print(f"  庄家洞察: 风险{result['bookmaker_insight']['risk_level']}")
    print(f"  球队DNA: {result['team_dna_comparison']['home_team']['name']} vs {result['team_dna_comparison']['away_team']['name']}")
    print(f"  风险雷达: {len(result['risk_radar']['dimensions'])}个维度")
    print(f"  比分热力图: {len(result['score_heatmap']['heatmap'])}行")

    print("\n信心度可视化:")
    for dim in result['recommendation_card']['confidence_visual'].values():
        print(f"  {dim['label']}: {dim['bar']} {dim['value']:.0f}%")

    print("\n✅ 前端数据生成测试通过\n")


def test_selector_report_preserves_mapping_api_and_context():
    match = {"league": "意甲", "give_ball": -1.5}
    candidates = [{"score": "2-1", "logic": "ai"}]
    score, info = select_final_score_v2(match_obj=match, direction="home", ai_top3=candidates)
    assert (score, info["match_type"], info["handicap"]) == ("2-0", "crushing", -1.5)

    context = MatchContext(**match, btts_rate=0.35, recent_avg_goals=2.8)
    report = select_final_score_v2(context=context, ai_candidates=candidates)
    assert report["final_score"] == "3-0"
    assert report["scenario_analysis"]["handicap"] == context.handicap == -1.5
    assert candidates == [{"score": "2-1", "logic": "ai"}]
    assert select_final_score_v2(context, [], "0-1")["final_score"] == "0-1"


def test_bookmaker_scale_and_missing_quote():
    missing = reverse_engineer_odds({})
    assert missing["trap_signals"] == []
    low = {"confidence": 1, "confidence_meaning": "百分制"}
    assert apply_bookmaker_adjustment(low, missing)["confidence"] == 1

    match = {"sp_0_0": 12}
    adjustment = reverse_engineer_odds(match)
    assert adjustment["confidence_adjustment"] == -0.15
    for initial, expected in [(0.75, 0.60), (75, 60)]:
        pred = apply_bookmaker_adjustment({"confidence": initial}, adjustment)
        assert pred["confidence"] == expected
        card = generate_elite_frontend_data(pred, match)["recommendation_card"]
        assert card["confidence_visual"]["ai"]["value"] == 60


def run_all_tests():
    """运行所有测试"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "   v27系统集成测试套件".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")
    print("\n")

    tests = [
        ("比分选择v2 - 碾压场景", test_scenario_1_milan_crushing),
        ("比分选择v2 - 防守场景", test_scenario_2_defensive_battle),
        ("比分选择v2 - 进球场景", test_scenario_3_big_goal_fest),
        ("球队DNA分析", test_team_dna_analysis),
        ("庄家赔率逆向", test_bookmaker_reverse),
        ("顶级前端数据", test_elite_frontend),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"❌ {name} 失败: {e}\n")
            failed += 1
        except Exception as e:
            print(f"❌ {name} 错误: {e}\n")
            failed += 1

    print("=" * 60)
    print(f"测试结果: {passed}通过, {failed}失败")
    print("=" * 60)

    if failed == 0:
        print("\n🎉 所有测试通过！v27系统集成成功！\n")
    else:
        print(f"\n⚠️  有{failed}个测试失败，请检查\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)


def test_live_dna_requires_sourced_venue_results_and_orients_away_templates():
    from team_style_dna import live_dna, profile_match
    assert calculate_dna_confidence("拉齐奥", "无档案", "2-1") is None
    assert profile_match("拉齐奥", "亚特兰大", "2-3") == {"home": "missing", "away": "signature"}
    row = {"fixture_id": 1, "score":"2-2", "source": "api_football", "source_url":"https://example.org/fixture",
           "kickoff_at":"2026-11-29T10:00:00Z", "captured_at":"2026-11-30T12:00:00Z", "venue_side":"away"}
    form = {"cutoff":"2026-12-06T12:00:00Z", "matches":[row, row, {**row, "fixture_id":2, "source_url":""},
            {**row, "fixture_id":3, "venue_side":"home"}, {**row, "fixture_id":4, "captured_at":"2026-12-07T00:00:00Z"}]}
    dna = live_dna("亚特兰大","away",form,"2-2")
    assert dna["recent_score_counts"] == {"2-2":1}
    assert "2-3" in dna["template_scores_home_away"] and dna["observed_primary_count"] == 1
    assert live_dna("拉齐奥","home",None,"2-1")["observed_primary_count"] is None
