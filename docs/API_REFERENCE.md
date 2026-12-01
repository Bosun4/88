# v27 API Reference

## Module: score_selector_v2.py

### select_final_score_v2()

**功能**: 根据比赛场景智能选择最合适的比分

**参数**:
```python
def select_final_score_v2(
    context: MatchContext,
    ai_candidates: List[Dict[str, Any]],
    fallback_score: str = "2-1"
) -> Dict[str, Any]
```

- `context`: 比赛上下文对象
- `ai_candidates`: AI推荐的候选比分列表
- `fallback_score`: 回退比分（默认"2-1"）

**返回**:
```python
{
    "final_score": str,          # 最终比分
    "match_type": str,           # 场景类型
    "confidence": float,         # 信心度
    "logic": str,                # 选择逻辑
    "top3_candidates": List[Dict],  # 前3候选
    "scenario_analysis": Dict    # 场景分析
}
```

---

### MatchContext

**构造函数**:
```python
MatchContext(
    league: str,              # 联赛名称
    home_team: str,           # 主队
    away_team: str,           # 客队
    home_rank: int = 10,      # 主队排名
    away_rank: int = 10,      # 客队排名
    sp_home: float = 2.0,     # 主胜赔率
    sp_draw: float = 3.5,     # 平局赔率
    sp_away: float = 3.5,     # 客胜赔率
    give_ball: float = 0.0,   # 让球数
    btts_rate: float = 0.5,   # 双方进球率
    recent_avg_goals: float = 2.5  # 近期场均进球
)
```

---

## Module: team_style_dna.py

### get_team_dna()

**功能**: 获取球队风格DNA

**参数**:
```python
def get_team_dna(team_name: str) -> Dict[str, Any]
```

**返回**:
```python
{
    "playstyle": str,           # 风格标签
    "signature_scores": List[str],  # 招牌比分
    "btts_baseline": int,       # BTTS基线
    "clean_sheet_rate": int,    # 零封率
    "big_win_rate": int,        # 大胜率
    "traits": List[str]         # 特征标签
}
```

---

### analyze_match_dna()

**功能**: 分析对决DNA

**参数**:
```python
def analyze_match_dna(
    home_team: str,
    away_team: str,
    league: str = ""
) -> Dict[str, Any]
```

**返回**:
```python
{
    "home_dna": Dict,           # 主队DNA
    "away_dna": Dict,           # 客队DNA
    "predicted_btts": float,    # 预期BTTS率
    "predicted_total_goals": float,  # 预期总进球
    "style_clash": str          # 风格对决描述
}
```

---

### calculate_dna_confidence()

**功能**: 计算比分与DNA的匹配度

**参数**:
```python
def calculate_dna_confidence(
    home_team: str,
    away_team: str,
    score: str
) -> float
```

**返回**: 0.0-1.0的匹配度

---

## Module: bookmaker_reverse.py

### reverse_engineer_odds()

**功能**: 逆向分析庄家赔率

**参数**:
```python
def reverse_engineer_odds(
    match_obj: Dict[str, Any]
) -> Dict[str, Any]
```

**match_obj 必需字段**:
```python
{
    "sp_home": float,
    "sp_draw": float,
    "sp_away": float,
    "sp_0_0": float,          # 可选
    "odds_movement": Dict,     # 可选
    "betting_dist": Dict       # 可选
}
```

**返回**:
```python
{
    "risk_level": str,         # low/medium/high
    "trap_signals": List[Dict],  # 陷阱信号
    "bookmaker_intent": Dict,  # 庄家意图
    "confidence_adjustment": float,  # 信心调整量
    "warnings": List[str]      # 警告信息
}
```

---

### apply_bookmaker_adjustment()

**功能**: 应用庄家分析结果调整预测

**参数**:
```python
def apply_bookmaker_adjustment(
    pred: Dict[str, Any],
    bookmaker_analysis: Dict[str, Any]
) -> Dict[str, Any]
```

**效果**:
- 高风险: 信心度-15%, 推荐等级降1-2级
- 中风险: 信心度-10%, 推荐等级降1级
- 低风险: 信心度-5%, 保持推荐等级

---

## Module: elite_frontend.py

### generate_elite_frontend_data()

**功能**: 生成完整前端展示数据

**参数**:
```python
def generate_elite_frontend_data(
    pred: Dict[str, Any],
    match_obj: Dict[str, Any]
) -> Dict[str, Any]
```

**返回结构**:
```python
{
    "recommendation_card": {
        "grade": str,              # A/B/C/D
        "grade_icon": str,         # 图标
        "predicted_score": str,
        "confidence_visual": Dict  # 多维度信心展示
    },
    "bookmaker_insight": {
        "risk_level": str,
        "risk_icon": str,
        "abnormal_signals": List[str],
        "bookmaker_intent": str,
        "action_advice": str
    },
    "team_dna_comparison": {
        "home_team": Dict,
        "away_team": Dict,
        "dna_advantage": str
    },
    "score_heatmap": {
        "heatmap": List[List[Dict]],  # 5x4矩阵
        "legend": List[Dict]
    },
    "odds_timeline": {
        "timeline": List[Dict],     # 24小时赔率变化
        "current_value": float
    },
    "risk_radar": {
        "dimensions": List[Dict],   # 6维度评分
        "overall_score": float
    }
}
```

---

### enhance_prediction_with_elite_frontend()

**功能**: 增强预测结果（内部集成用）

**参数**:
```python
def enhance_prediction_with_elite_frontend(
    pred: Dict[str, Any],
    match_obj: Dict[str, Any]
) -> Dict[str, Any]
```

**效果**: 在pred中添加"elite_frontend"字段

---

## Module: predict.py (主模块)

### run_predictions()

**功能**: 运行完整预测流程（v27已集成所有新模块）

**参数**:
```python
def run_predictions(
    matches: List[Dict[str, Any]],
    config: Optional[Dict] = None
) -> List[Dict[str, Any]]
```

**返回**: 增强后的预测结果列表

**v27新增字段**:
```python
{
    # ... 原有字段
    "team_dna_analysis": Dict,      # 球队DNA分析
    "bookmaker_analysis": Dict,      # 庄家逆向分析
    "elite_frontend": Dict,          # 完整前端数据
    "validation_warnings": List[str] # 包含v27模块状态
}
```

---

## 配置常量

### score_selector_v2.py

```python
# 场景识别阈值
CRUSHING_THRESHOLD = {
    "rank_diff": 10,
    "sp_home_max": 1.4,
    "give_ball_min": 1.5
}

DEFENSIVE_THRESHOLD = {
    "btts_max": 0.35,
    "avg_goals_max": 1.8
}

BIG_GOAL_THRESHOLD = {
    "btts_min": 0.65,
    "avg_goals_min": 3.0
}

BALANCED_THRESHOLD = {
    "rank_diff_max": 5,
    "give_ball_range": 0.5
}

# 比分候选池
CRUSHING_SCORES = ["3-0", "4-0", "3-1", "4-1", "5-0"]
DEFENSIVE_SCORES = ["0-0", "1-0", "0-1", "1-1"]
BIG_GOAL_SCORES = ["2-2", "3-2", "2-3", "3-3", "4-2"]
BALANCED_SCORES = ["1-1", "2-1", "1-2", "2-2"]
```

### team_style_dna.py

```python
# DNA匹配权重
CONFIDENCE_WEIGHTS = {
    "signature_match": 0.5,
    "style_match": 0.3,
    "league_match": 0.2
}

# 风格类型
PLAYSTYLES = [
    "进攻狂魔",
    "防守大师",
    "控制大师",
    "保级求生"
]
```

### bookmaker_reverse.py

```python
# 风险阈值
RISK_THRESHOLDS = {
    "extreme_low_odds": 1.3,
    "zero_zero_high_odds": 9.0,
    "odds_drop_pct": 0.10,
    "betting_mismatch_pct": 0.05
}

# 风险等级
RISK_LEVELS = ["low", "medium", "high"]
```

---

## 错误处理

所有模块都采用graceful degradation策略：

```python
try:
    result = select_final_score_v2(context, candidates)
except Exception as e:
    # 自动回退到旧逻辑
    result = {"final_score": "2-1", "logic": "fallback"}
```

模块加载失败时的开关：
```python
SCORE_SELECTOR_V2_ENABLED = False  # 自动设置
TEAM_DNA_ENABLED = False
BOOKMAKER_REVERSE_ENABLED = False
ELITE_FRONTEND_ENABLED = False
```

---

## 性能考虑

- **比分选择v2**: O(n) 时间复杂度，n为候选数量（通常<20）
- **DNA分析**: O(1) 字典查找
- **庄家逆向**: O(m) 时间复杂度，m为赔率变动记录数（通常<100）
- **前端生成**: O(1) 数据组装

**总开销**: 单场比赛<10ms

---

## 版本兼容性

- Python 3.7+
- 依赖: 无额外第三方库（纯Python实现）
- 向后兼容: v26及更早版本的数据格式完全兼容

---

## 调试模式

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

# 查看中间结果
result = select_final_score_v2(context, candidates)
print(result['scenario_analysis'])  # 场景分析详情
print(result['all_candidates'])     # 所有候选比分
```

---

## 最佳实践

1. **比分选择**: 始终提供完整的MatchContext
2. **DNA分析**: 未知球队会回退到联赛DNA，不会报错
3. **庄家逆向**: 至少需要三项赔率（主平客），其余字段可选
4. **前端生成**: 确保pred中有基础字段（confidence, predicted_score等）

---

**完整代码示例**: 参见 `tests/test_v27_integration.py`
