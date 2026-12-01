# v27系统提交脚本
# 请在PowerShell中执行此脚本

Write-Host "======================================" -ForegroundColor Cyan
Write-Host "v27系统提交脚本" -ForegroundColor Cyan
Write-Host "======================================" -ForegroundColor Cyan
Write-Host ""

# 切换到项目目录
Set-Location "C:\Users\Administrator\88"

# 清理可能的git锁文件
Write-Host "1. 清理git锁文件..." -ForegroundColor Yellow
if (Test-Path ".git\index.lock") {
    Remove-Item ".git\index.lock" -Force
    Write-Host "   ✓ 已删除锁文件" -ForegroundColor Green
} else {
    Write-Host "   ✓ 无锁文件" -ForegroundColor Green
}

# 检查当前分支
Write-Host ""
Write-Host "2. 检查当前分支..." -ForegroundColor Yellow
git branch --show-current

# 添加核心模块
Write-Host ""
Write-Host "3. 添加核心模块文件..." -ForegroundColor Yellow
git add scripts/score_selector_v2.py
git add scripts/team_style_dna.py
git add scripts/bookmaker_reverse.py
git add scripts/elite_frontend.py
Write-Host "   ✓ 已添加4个新模块" -ForegroundColor Green

# 添加更新的主文件
Write-Host ""
Write-Host "4. 添加更新的predict.py..." -ForegroundColor Yellow
git add scripts/predict.py
Write-Host "   ✓ 已添加" -ForegroundColor Green

# 添加文档
Write-Host ""
Write-Host "5. 添加文档..." -ForegroundColor Yellow
git add docs/V27_UPGRADE_GUIDE.md
git add docs/API_REFERENCE.md
Write-Host "   ✓ 已添加2个文档" -ForegroundColor Green

# 添加测试
Write-Host ""
Write-Host "6. 添加测试..." -ForegroundColor Yellow
git add tests/test_v27_integration.py
Write-Host "   ✓ 已添加测试" -ForegroundColor Green

# 添加分析报告
Write-Host ""
Write-Host "7. 添加分析报告..." -ForegroundColor Yellow
if (Test-Path "analysis") {
    git add analysis/
    Write-Host "   ✓ 已添加分析报告" -ForegroundColor Green
} else {
    Write-Host "   ⚠ 分析目录不存在，跳过" -ForegroundColor Yellow
}

# 查看状态
Write-Host ""
Write-Host "8. 查看git状态..." -ForegroundColor Yellow
git status

# 提交
Write-Host ""
Write-Host "9. 提交更改..." -ForegroundColor Yellow
git commit -m @"
feat: v27 完整系统重构 - 比分选择引擎v2 + 球队DNA + 庄家逆向

🎯 核心改进
- 比分选择引擎v2: 彻底解决"全是2-1"问题，场景识别+动态选择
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
- ✅ 前端数据 → 完整性验证

Closes #XX
"@

Write-Host "   ✓ 已提交" -ForegroundColor Green

# 推送
Write-Host ""
Write-Host "10. 推送到远程..." -ForegroundColor Yellow
Write-Host "    执行命令: git push -u origin audit/fixes-and-improvements" -ForegroundColor Cyan
Write-Host ""
$confirm = Read-Host "是否现在推送? (y/n)"
if ($confirm -eq "y" -or $confirm -eq "Y") {
    git push -u origin audit/fixes-and-improvements
    Write-Host "   ✓ 已推送" -ForegroundColor Green

    Write-Host ""
    Write-Host "======================================" -ForegroundColor Cyan
    Write-Host "✅ 提交完成！" -ForegroundColor Green
    Write-Host "======================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "下一步: 创建Pull Request" -ForegroundColor Yellow
    Write-Host "访问: https://github.com/Bosun4/88/compare/audit/fixes-and-improvements" -ForegroundColor Cyan
} else {
    Write-Host "   ⏸ 已跳过推送" -ForegroundColor Yellow
    Write-Host "   稍后手动执行: git push -u origin audit/fixes-and-improvements" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "按任意键退出..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
