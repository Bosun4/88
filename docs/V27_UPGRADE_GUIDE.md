# v27 系统升级文档

## 🎯 升级概览

**版本**: v27  
**发布日期**: 2026-11-30  
**核心改进**: 三层深度重构，彻底解决"全是2-1"问题

---

## 📊 新增模块

### 1. 智能比分选择引擎 v2 (`score_selector_v2.py`)

**解决的问题**: 旧系统无论什么比赛都倾向推荐2-1，不符合实际场景

**核心功能**:
- **场景识别**: 自动识别碾压、防守、进球大战、均势对决
- **动态选择**: 根据场景从候选池智能选择最匹配的比分
- **多维度验证**: 结合赔率、让球、BTTS率、历史进球

**使用示例**:
```python
from score_selector_v2 import select_final_score_v2, MatchContext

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

ai_candidates = [
    {"score": "2-1", "probability": 0.35},
    {"score": "1-0", "probability": 0.25},
    {"score": "2-0", "probability": 0.20},
]

result = select_final_score_v2(context, ai_candidates)
# result['final_score'] = '3-0'  # 碾压场景自动选择大胜比分
# result['match_type'] = 'crushing'
```

**场景分类标准**:
- **碾压场景**: 实力差距≥10名，让球≥1.5，主胜赔率<1.4
  - 推荐比分: 3-0, 4-0, 3-1, 4-1
- **防守大战**: BTTS率<0.35，近期场均<1.8球
  - 推荐比分: 0-0, 1-0, 0-1, 1-1
- **进球大战**: BTTS率>0.65，近期场均>3.0球，赔率均衡
  - 推荐比分: 2-2, 3-2, 2-3, 3-3
- **均势对决**: 实力接近，让球±0.5内
  - 推荐比分: 1-1, 2-1, 1-2, 2-2

---

### 2. 球队风格DNA数据库 (`team_style_dna.py`)

**解决的问题**: 缺乏对球队基因的深层理解，无法识别"AC米兰式1-0"

**核心功能**:
- **20支顶级球队档案**: 包含拜仁、巴萨、米兰、利物浦等
- **招牌比分识别**: 每队3-5个高频比分（如米兰: 1-0 43%, 2-1 28%）
- **风格分类**: 进攻型、防守型、控制型、保级型
- **DNA匹配度计算**: 评估比分与球队风格的契合度

**使用示例**:
```python
from team_style_dna import analyze_match_dna, calculate_dna_confidence

# 分析对决
dna = analyze_match_dna("AC米兰", "卡利亚里", "意甲")
# dna['home_dna']['playstyle'] = '防守大师'
# dna['predicted_btts'] = 0.38
# dna['style_clash'] = '主队防守压制客队进攻'

# 计算比分匹配度
conf_1_0 = calculate_dna_confidence("AC米兰", "卡利亚里", "1-0")
# conf_1_0 = 0.86  (86%匹配度，非常高)

conf_3_3 = calculate_dna_confidence("AC米兰", "卡利亚里", "3-3")
# conf_3_3 = 0.12  (12%匹配度，完全不符合米兰风格)
```

**数据库结构**:
```python
TEAM_STYLE_DNA = {
    "AC米兰": {
        "playstyle": "防守大师",
        "signature_scores": ["1-0", "2-1", "1-1"],
        "btts_baseline": 35,  # 低BTTS率
        "clean_sheet_rate": 52,  # 高零封率
    },
    "拜仁慕尼黑": {
        "playstyle": "进攻狂魔",
        "signature_scores": ["3-0", "4-1", "2-0"],
        "btts_baseline": 58,
        "big_win_rate": 42,
    },
    # ... 更多球队
}
```

---

### 3. 庄家赔率逆向分析引擎 (`bookmaker_reverse.py`)

**解决的问题**: 无法识别庄家设置的赔率陷阱，经常中招

**核心功能**:
- **陷阱识别**: 诱盘、造热、反向Steam
- **异常检测**: 赔率与投注热度不匹配
- **风险评级**: low/medium/high三级风险
- **信心调整**: 根据风险降低预测信心度

**陷阱类型**:

1. **极低赔诱盘** (极深让球陷阱)
   - 检测: 主胜赔率<1.3，让球<-1.5
   - 意图: 诱导买主胜大球，实际可能小胜或平

2. **0-0高赔信号**
   - 检测: 0-0赔率>9.0
   - 解读: 庄家暗示大球

3. **投注热度异常**
   - 检测: 赔率降10%但投注量未增
   - 意图: 庄家主动降赔造势

4. **比分簇矛盾**
   - 检测: 小比分赔率低但总进球大球赔率也低
   - 结论: 存在矛盾，需警惕

**使用示例**:
```python
from bookmaker_reverse import reverse_engineer_odds, apply_bookmaker_adjustment

match_obj = {
    "sp_home": 1.28,  # 极低
    "sp_draw": 6.5,
    "sp_away": 11.0,
    "sp_0_0": 15.0,
    "odds_movement": {
        "home": [1.35, 1.32, 1.28],  # 持续下降
    },
    "betting_dist": {
        "home": 0.38,  # 投注不足40%
    }
}

analysis = reverse_engineer_odds(match_obj)
# analysis['risk_level'] = 'high'
# analysis['trap_signals'] = [
#     {"type": "extreme_low_odds", "severity": "high"},
#     {"type": "odds_betting_mismatch", "severity": "medium"}
# ]

# 应用到预测
pred = {"confidence": 0.85, "recommendation_grade": "A"}
pred = apply_bookmaker_adjustment(pred, analysis)
# pred['confidence'] = 0.70  # 降低15个点
# pred['recommendation_grade'] = "B"  # 降一级
```

---

### 4. 顶级前端数据生成器 (`elite_frontend.py`)

**解决的问题**: 前端展示单薄，无法体现系统的深度分析

**核心功能**:
- **多维度信心展示**: AI信心、赔率价值、DNA匹配、历史胜率
- **庄家逆向分析卡片**: 展示陷阱、风险、意图
- **球队DNA对比**: 可视化风格对决
- **比分热力图**: 5×4矩阵展示所有可能比分
- **实时赔率追踪**: 24小时赔率变化曲线
- **风险评估雷达图**: 6维度综合评分

**数据结构**:
```python
{
    "recommendation_card": {
        "grade": "A",
        "grade_icon": "⭐",
        "predicted_score": "1-0",
        "confidence_visual": {
            "ai": {"value": 85, "bar": "████████░░", "label": "AI信心"},
            "odds_value": {"value": 68, "bar": "██████░░░░"},
            "dna_match": {"value": 92, "bar": "█████████░"},
            "historical": {"value": 73, "bar": "███████░░░"}
        }
    },
    "bookmaker_insight": {
        "risk_level": "medium",
        "risk_icon": "⚠️",
        "abnormal_signals": ["主胜赔率偏低", "0-0高赔9.5倍"],
        "bookmaker_intent": "诱导买主胜，实际可能平局",
        "action_advice": "建议降低投注金额或观望"
    },
    "team_dna_comparison": {
        "home_team": {
            "name": "AC米兰",
            "playstyle": "防守大师",
            "signature_scores": ["1-0", "2-1", "1-1"],
            "traits": ["单球小胜", "防守稳固", "零封能力强"]
        },
        "away_team": {
            "name": "卡利亚里",
            "playstyle": "保级求生",
            "signature_scores": ["0-1", "1-1", "0-2"],
            "traits": ["客场弱势", "进球困难"]
        }
    },
    "score_heatmap": {
        "heatmap": [
            [
                {"score": "0-0", "probability": 0.08, "level": "possible", "icon": "🟦"},
                {"score": "0-1", "probability": 0.12, "level": "possible", "icon": "🟦"},
                // ... 20个比分
            ]
        ]
    },
    "risk_radar": {
        "dimensions": [
            {"name": "AI信心度", "value": 85, "max": 100},
            {"name": "赔率价值", "value": 68, "max": 100},
            {"name": "DNA匹配", "value": 92, "max": 100},
            {"name": "庄家风险", "value": 60, "max": 100},
            {"name": "历史准确", "value": 73, "max": 100},
            {"name": "数据完整", "value": 100, "max": 100}
        ],
        "overall_score": 78
    }
}
```

---

## 🔧 集成方式

所有新模块已集成到 `predict.py` 的 `adapt_ai_to_frontend` 函数中：

```python
# v27新增模块自动执行流程:

1. 比分选择v2 → 在score_policy中优先调用
2. 球队DNA分析 → 在adapt_ai_to_frontend末尾执行
3. 庄家逆向分析 → 执行后调整信心度和推荐等级
4. 前端数据生成 → 最后一步，包装所有数据
```

**开关控制**:
```python
SCORE_SELECTOR_V2_ENABLED = True  # 比分选择v2
TEAM_DNA_ENABLED = True           # 球队DNA
BOOKMAKER_REVERSE_ENABLED = True  # 庄家逆向
ELITE_FRONTEND_ENABLED = True     # 前端增强
```

---

## 📈 效果对比

### 旧系统 (v26之前)

**场景**: AC米兰 (第2名) vs 卡利亚里 (第17名)
- 预测比分: **2-1** (千篇一律)
- 实际比分: 1-0
- 问题: 未识别米兰的1-0基因

---

### 新系统 (v27)

**同场景**:
1. **比分选择v2** 识别为"碾压场景"
2. **球队DNA** 匹配米兰"防守大师"风格
3. **庄家逆向** 检测到主胜1.35低赔，给出风险警示
4. **最终输出**:
   - 预测比分: **1-0** (DNA高匹配度86%)
   - Top3: 1-0 (38%), 2-0 (22%), 3-0 (15%)
   - 推荐等级: A级 (庄家风险已调整)
   - 前端展示: 完整的多维度分析

---

## 🧪 测试验证

运行集成测试:
```bash
cd C:\Users\Administrator\88
python tests/test_v27_integration.py
```

**测试覆盖**:
- ✅ 碾压场景 → 输出3-0/4-0
- ✅ 防守场景 → 输出0-0/1-0
- ✅ 进球场景 → 输出2-2/3-2
- ✅ DNA匹配度计算
- ✅ 庄家陷阱识别
- ✅ 前端数据完整性

---

## 📝 使用指南

### 场景1: 预测单场比赛

```python
from scripts.predict import run_predictions

matches = [{
    "id": 1,
    "league": "意甲",
    "home_team": "AC米兰",
    "away_team": "卡利亚里",
    "sp_home": 1.35,
    "sp_draw": 5.2,
    "sp_away": 8.0,
    # ... 其他数据
}]

results = run_predictions(matches)
prediction = results[0]

# 访问新增数据
print(prediction['predicted_score'])  # 最终比分
print(prediction['team_dna_analysis'])  # DNA分析
print(prediction['bookmaker_analysis'])  # 庄家分析
print(prediction['elite_frontend'])  # 完整前端数据
```

### 场景2: 单独使用各模块

```python
# 仅使用比分选择
from score_selector_v2 import select_final_score_v2, MatchContext
result = select_final_score_v2(context, candidates)

# 仅使用DNA分析
from team_style_dna import analyze_match_dna
dna = analyze_match_dna("拜仁", "多特", "德甲")

# 仅使用庄家逆向
from bookmaker_reverse import reverse_engineer_odds
analysis = reverse_engineer_odds(match_obj)

# 仅生成前端数据
from elite_frontend import generate_elite_frontend_data
frontend = generate_elite_frontend_data(pred, match_obj)
```

---

## ⚙️ 配置参数

### 比分选择v2参数

```python
# score_selector_v2.py

CRUSHING_THRESHOLD = {
    "rank_diff": 10,      # 实力差距
    "sp_home_max": 1.4,   # 主胜赔率上限
    "give_ball_min": 1.5  # 让球下限
}

DEFENSIVE_THRESHOLD = {
    "btts_max": 0.35,     # BTTS率上限
    "avg_goals_max": 1.8  # 场均进球上限
}

BIG_GOAL_THRESHOLD = {
    "btts_min": 0.65,     # BTTS率下限
    "avg_goals_min": 3.0  # 场均进球下限
}
```

### DNA匹配权重

```python
# team_style_dna.py

CONFIDENCE_WEIGHTS = {
    "signature_match": 0.5,  # 招牌比分权重50%
    "style_match": 0.3,      # 风格匹配权重30%
    "league_match": 0.2      # 联赛匹配权重20%
}
```

### 庄家风险阈值

```python
# bookmaker_reverse.py

RISK_THRESHOLDS = {
    "extreme_low_odds": 1.3,       # 极低赔阈值
    "zero_zero_high_odds": 9.0,    # 0-0高赔阈值
    "odds_drop_pct": 0.10,         # 赔率下降阈值10%
    "betting_mismatch_pct": 0.05   # 投注不匹配阈值5%
}
```

---

## 🐛 已知限制

1. **球队DNA数据库**: 目前仅覆盖20支顶级球队，小球队回退到联赛DNA
2. **庄家分析**: 需要完整的赔率变动数据，部分数据源可能不全
3. **比分选择**: 极端情况（如杯赛点球大战）可能判断不准

---

## 🚀 未来计划

- [ ] 扩展DNA数据库至100+球队
- [ ] 增加历史交锋DNA分析
- [ ] 实时赔率监控与预警
- [ ] 加入天气、伤停等外部因素
- [ ] 多语言前端数据支持

---

## 📞 技术支持

- 项目地址: https://github.com/Bosun4/88
- 文档目录: `C:\Users\Administrator\88\docs\`
- 测试目录: `C:\Users\Administrator\88\tests\`

---

**v27 - 让预测更智能，让比分更真实** 🎯
