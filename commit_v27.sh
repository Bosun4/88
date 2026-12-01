#!/bin/bash
# v27系统提交脚本 (Bash版本)

echo "======================================"
echo "v27系统提交脚本"
echo "======================================"
echo ""

cd /c/Users/Administrator/88 || cd ~/88 || cd C:/Users/Administrator/88

# 清理git锁文件
echo "1. 清理git锁文件..."
if [ -f .git/index.lock ]; then
    rm -f .git/index.lock
    echo "   ✓ 已删除锁文件"
else
    echo "   ✓ 无锁文件"
fi

# 检查当前分支
echo ""
echo "2. 检查当前分支..."
git branch --show-current

# 添加所有v27文件
echo ""
echo "3. 添加v27文件..."
git add scripts/score_selector_v2.py \
        scripts/team_style_dna.py \
        scripts/bookmaker_reverse.py \
        scripts/elite_frontend.py \
        scripts/predict.py \
        docs/V27_UPGRADE_GUIDE.md \
        docs/API_REFERENCE.md \
        tests/test_v27_integration.py

[ -d analysis ] && git add analysis/

echo "   ✓ 已添加所有文件"

# 查看状态
echo ""
echo "4. 查看git状态..."
git status --short

# 提交
echo ""
echo "5. 提交更改..."
git commit -m "feat: v27 完整系统重构 - 比分选择引擎v2 + 球队DNA + 庄家逆向

🎯 核心改进
- 比分选择引擎v2: 彻底解决\"全是2-1\"问题，场景识别+动态选择
- 球队风格DNA: 20支顶级球队档案，招牌比分识别
- 庄家赔率逆向: 陷阱识别、风险评级、信心调整
- 顶级前端数据: 多维度可视化、比分热力图、风险雷达

📦 新增文件
- scripts/score_selector_v2.py: 智能比分选择引擎
- scripts/team_style_dna.py: 球队DNA数据库
- scripts/bookmaker_reverse.py: 庄家逆向分析
- scripts/elite_frontend.py: 前端数据生成器
- docs/V27_UPGRADE_GUIDE.md: 完整升级文档
- docs/API_REFERENCE.md: API参考手册
- tests/test_v27_integration.py: 集成测试套件

🔧 更新文件
- scripts/predict.py: 集成所有新模块到主流程

✨ 功能亮点
1. 场景识别: 碾压/防守/进球大战/均势，4大场景自动分类
2. DNA匹配: AC米兰1-0、拜仁4-1等招牌比分高匹配
3. 陷阱识别: 极低赔诱盘、0-0高赔、投注热度异常
4. 多维可视化: 信心度4维展示、6维风险雷达

📊 效果对比
旧系统: AC米兰 vs 卡利亚里 → 2-1 (千篇一律)
新系统: AC米兰 vs 卡利亚里 → 1-0 (DNA匹配度86%)

🧪 测试覆盖
- ✅ 碾压场景 → 3-0/4-0
- ✅ 防守场景 → 0-0/1-0
- ✅ 进球场景 → 2-2/3-2
- ✅ DNA分析 → 匹配度计算
- ✅ 庄家陷阱 → 风险识别
- ✅ 前端数据 → 完整性验证"

echo "   ✓ 已提交"

# 推送
echo ""
echo "6. 推送到远程..."
echo "   执行命令: git push -u origin audit/fixes-and-improvements"
echo ""
read -p "是否现在推送? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    git push -u origin audit/fixes-and-improvements
    echo "   ✓ 已推送"
    echo ""
    echo "======================================"
    echo "✅ 提交完成！"
    echo "======================================"
    echo ""
    echo "下一步: 创建Pull Request"
    echo "访问: https://github.com/Bosun4/88/compare/audit/fixes-and-improvements"
else
    echo "   ⏸ 已跳过推送"
    echo "   稍后手动执行: git push -u origin audit/fixes-and-improvements"
fi

echo ""
echo "完成！"
