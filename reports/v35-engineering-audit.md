# v35 工程审计与最近两轮核对

基线：main 51740a4，2026-12-21，北京时间。按实际写入时间而非竞彩业务日排序；12 月 20 日业务日还有一份于 19 日 06:50 生成的预览，早于下表两次运行。

| 生成时间与快照 | 场次 | GPT 原判 → 发布 2-1 | 原始评级 → 发布评级 | API-Football 缺口 |
| --- | ---: | --- | --- | --- |
| [12-19 07:15:58](../data/snapshots/2026-12-19_today_morning_20261219_071558.json) | 18 | 6 → 7（38.9%） | 18 D → 18 D | 18 场来源拒绝，旧流程又各记了一次匹配失败 |
| [12-20 05:26:46](../data/snapshots/2026-12-20_today_morning_20261220_052646.json) | 15 | 7 → 6（40.0%） | 15 D → 15 D | 14 场 access 拒绝；法国杯旧映射缺失 1 场 |

取 matches.today[].prediction.role_reports.final.report 与发布的 prediction 作同场比较。两轮的请求记录分别为 54、45，型号均为 gpt-6.3-astra。19 日布伦特、莱红牛从 1-1 调整为 2-1，曼城从 2-1 调整为 2-0；20 日诺丁汉从 2-1 调整为 1-0。集中既可来自初始输出，也可来自后处理。两轮无精选不能归因于本地统一降档。供应商 access 类别不能区分具体账号、套餐或凭据问题；别名表无法恢复被拒绝的请求。

[前向复盘](../data/forward_review.json) 的全部已结算场次：主比分 12/107（11.2%）、方向 45/107（42.1%），GPT 原判 13/107、方向 47/107；有完整三方配对的 97 场主比分 12、GPT 13、备选 12。结构化风险与前三次选各覆盖 21/107，均可含多项，不能当单选命中。此处没有按结果筛样或用重放改写前向成绩。

## 工程改动

- A：将证据编译、闸门、角色编排及历史提示函数分别迁至 evidence_builder、gates、ai_panel；共享转换、传输、解析与历史适配单列。predict.py 从 6861 行缩到 900 行，以原路径导出。移除同名覆盖，按原生效定义迁移。拆分时比较了 58 个公开签名、15 份证据与适配结果和提示词指纹；单纯搬迁阶段一致。后续按要求更改选择器兜底默认值，并新增审计等字段。旧提示函数仅供兼容，生产运行仍只允许 panel。
- B：空候选按主胜 1-0、客胜 0-1、平或未知 1-1 回退；显式兜底优先。三项重复时用同方向邻近候选作对照。均势选择考虑让球、攻势和双方进球。现行面板绕过旧 v27 选择器，故另在精选前独立复核整轮，以有效未弃权预测为分母。严格超过 40% 才处理，优先复核未推荐且信心较低者；保护已升档、已推荐、让球冲突、正式备选和已否决项。面板只采用已有同向候选；不足时标 review_only，比例不保证必降至 40%。保留原角色、原审计和替换前后记录。小样本可能没有可替换的余量。
- C：采集优先使用 API-Football 自有赛事 ID，并核对联赛、UTC 时刻、球队身份与赛季。无 ID 时先精确别名，再尝试一方精确、另一方相似度至少 0.90 且候选唯一的匹配；歧义拒绝。补联赛与球队别名。国际赔率沿用精确匹配；赛果绑定仍使用原严格规则。collection_diagnostics 区分拒绝、未匹配、候选相似度、赛季冲突和统计缺项。runtime.schedule.enrich 按双方赛季统计是否完整计算失败率，严格超过 30% 才告警；空轮为 null。
- D：gate_log 记录 gate、reason、max_tier（仅暂停推荐时可为 null），gate_trace 汇总触发项、最终层级和通过状态。开赛或整轮审核后再次同步，并用最终状态重建精选。提示性规则仍只作提示；推荐闸门不改比分方向。
- E：GitHub Actions 变量 TIERED_DISPLAY_ENABLED 默认 true；false 关闭分层。B_PRIMARY_SIGNAL 默认 direction，可设 handicap，缺有效让球路径时回到方向。S/A 且推荐通过才突出比分，B/C/D 默认突出方向，原比分仍在 predicted_score 与展开区。edge_vs_market 只对完整独立方向概率与三项有效报价计算原概率减去水市场占比；当前比分链路留 null。缺少新字段的旧 JSON 按原页面方式读。页面 v35 和历史数据的策略版本分别标注。
- F：保留角色、模型、提示、地址、赛前证据隔离，加入赛事、日期和让球键，TTL 默认及上限 1800 秒。沿用 refresh_ai。cache_hit 表示至少一个角色命中缓存（含失败缓存），partial_panel 表示只有一组初审有效，终审是否有效另看角色状态。每场预留三次，每轮 180 次、5400 秒阶段启动期限、单请求最多 180 秒，未增加重试。VMAX_MAIN_LOCK_STALE_SECONDS 默认 7200；进程仍持有系统锁时不得接管，非持有者不能删除锁。

## 验证与边界

分阶段运行 py_compile 与专项回归。全量 Python 676 项，Node 42 项；Chromium 用原快照和本地模拟分层字段检查 1440 与 390 像素两种视口，无脚本异常或横向溢出。两轮 33 场将发布记录复制到内存运行分布检查，0 场改写；最新 15 场用原始终审重走适配，比分、方向、评级与推荐通过状态各 0 处差异。10 场重复 2-1 的合成输入改 6 场，保留 4 场，方向不变。

复现：在仓库根目录运行 `python -m pytest -q` 和 `node tests/frontend_fixtures.cjs`。未调用真实 GPT 或付费来源，没有新校准模型、结算调整或命中率提升承诺。历史预测与账本按原样保留，下一次人工运行才会生成带新字段的数据。

## 文件清单

- `.github/workflows/predict.yml`
- `README.md`
- `reports/v35-engineering-audit.md`
- `assets/dashboard.js`
- `assets/terminal.css`
- `index.html`
- `scripts/ai_panel.py`
- `scripts/ai_response.py`
- `scripts/ai_transport.py`
- `scripts/display_policy.py`
- `scripts/evidence_builder.py`
- `scripts/fetch_data.py`
- `scripts/fixture_match.py`
- `scripts/gates.py`
- `scripts/global_odds.py`
- `scripts/international.py`
- `scripts/joint_refine.py`
- `scripts/legacy_adapter.py`
- `scripts/linked_markets.py`
- `scripts/main.py`
- `scripts/panel.py`
- `scripts/predict.py`
- `scripts/prediction_utils.py`
- `scripts/prematch_guard.py`
- `scripts/score_integration_patch.py`
- `scripts/score_policy.py`
- `scripts/score_selector_v2.py`
- `scripts/score_watch.py`
- `scripts/secondary_score.py`
- `scripts/single_pass.py`
- `tests/frontend_fixtures.cjs`
- `tests/test_family_debate_referee.py`
- `tests/test_refactor_v35.py`
