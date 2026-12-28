'use strict';
/* Dependency-free renderer; exported helpers also run in offline contract tests. */
var Dashboard = (() => {
  const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const text = v => typeof v === 'object' && v !== null ? JSON.stringify(v, null, 2) : String(v ?? '');
  const present = v => v !== null && v !== undefined && v !== '';
  const num = v => typeof v === 'number' && Number.isFinite(v) ? v : null;
  const awareTime = v => typeof v === 'string' && /(?:Z|[+-]\d\d:\d\d)$/.test(v) ? Date.parse(v) : NaN;
  const snapshotTime = d => {
    const v = d.update_time || d.generated_at || d.updated_at || '';
    return /^(\d{4}-\d\d-\d\d)[ T]\d\d:\d\d(?::\d\d)?$/.test(v) ? Date.parse(v.replace(' ', 'T') + '+08:00') : awareTime(v);
  };
  const day = t => Number.isFinite(t) ? new Intl.DateTimeFormat('en-CA', {timeZone:'Asia/Shanghai', year:'numeric',month:'2-digit',day:'2-digit'}).format(t) : '';
  const dateTime = t => Number.isFinite(t) ? new Intl.DateTimeFormat('zh-CN', {timeZone:'Asia/Shanghai', dateStyle:'medium',timeStyle:'short'}).format(t) : '时间待核验';
  function getMatches(d) {
    if (Array.isArray(d.matches)) return d.matches;
    if (d.matches && typeof d.matches === 'object') return Object.values(d.matches).filter(Array.isArray).flat();
    return Array.isArray(d.predictions) ? d.predictions : [];
  }
  function probabilities(p) {
    const a = Object.prototype.hasOwnProperty.call(p, 'direction_probs') ? ['home','draw','away'].map(k => p.direction_probs?.[k]) : [p.home_win_pct,p.draw_pct,p.away_win_pct];
    if (!a.every(v => num(v) !== null && v >= 0 && v <= 100)) return null;
    const sum = a.reduce((s,v) => s + v, 0);
    return sum >= 98 && sum <= 102 ? a : null;
  }
  function canonicalScore(value) {
    const m = String(value ?? '').trim().match(/^(\d{1,2})\s*[-:：]\s*(\d{1,2})$/);
    return m ? Number(m[1]) + '-' + Number(m[2]) : '';
  }
  function riskScores(p) {
    const result = [];
    const add = (score, reason, label) => {
      score = canonicalScore(score);
      if (!score || score === canonicalScore(p.predicted_score)) return;
      if (!result.some(r => r.score === score && (r.label === '副文比分') === (label === '副文比分'))) result.push({score, reason:text(reason), label});
    };
    const candidates = p.risk_score_candidates || [];
    for (const r of Array.isArray(candidates) ? candidates : []) add(typeof r === 'string' ? r : r.score, r.reason || r.logic || '', r.risk_type || '风险 D');
    // Market-implied tails are shown separately from model risk predictions.
    const prose = [p.reason,p.ai_native_reason,p.final_ai_analysis,p.contextual_logic,p.tail_risk,p.grok_analysis].map(text).join('\n');
    for (const hit of prose.matchAll(/\b(\d{1,2}[-:：]\d{1,2})\b/g)) if (canonicalScore(hit[1]) !== canonicalScore(p.predicted_score)) add(hit[1], '来自原文提及；未必是明确推荐', '副文比分');
    return result;
  }
  function normalizeMatch(m, d, now, index) {
    const p = m.prediction || m;
    const kickoff = awareTime(m.kickoff_at || m.kickoff || m.commence_time);
    const stamp = snapshotTime(d);
    const invalidSnapshot = !Number.isFinite(stamp) || stamp > now + 300000;
    const expired = Number.isFinite(stamp) && now - stamp > 86400000;
    const matchDay = Number.isFinite(kickoff) ? day(kickoff) : String(m.date || '').slice(0,10);
    const state = expired || (matchDay && matchDay < day(now)) || (Number.isFinite(kickoff) && kickoff <= now) ? 'stale' : invalidSnapshot || !Number.isFinite(kickoff) ? 'unknown' : 'fresh';
    const abstain = p.is_abstain === true || p.final_direction === 'abstain' || !canonicalScore(p.predicted_score);
    const tier = p.recommendation?.tier || p.recommendation_tier || 'unknown';
    const eligible = state === 'fresh' && !abstain && p.recommend_gate_pass === true && p.recommendation?.is_recommended === true && ['S','A','B'].includes(tier) && ['main','small','hedge'].includes(p.recommendation?.bet_action) && (!p.prematch_status || p.prematch_status === 'eligible');
    const settled = d.runtime?.scenario_review?.games?.find(g => g?.league === m.league &&
      g.home_team === m.home_team && g.away_team === m.away_team && awareTime(g.kickoff_at) === kickoff &&
      awareTime(g.observed_at) >= kickoff + 90*60000 && awareTime(g.observed_at) <= now &&
      canonicalScore(g.actual_score) && g.period === '90min');
    const late = (d.lateMatches||[]).find(x=>x?.match_id && x.match_id===m.match_id && x.league===m.league && x.home_team===m.home_team && x.away_team===m.away_team &&
      x.early_capture===m.captured_at && awareTime(x.kickoff_at)===kickoff && awareTime(x.checked_at)<kickoff && awareTime(x.checked_at)<=now);
    return {raw:m,p,settled,late,index,key:'match-'+index,home:m.home_team || m.home || '主队',away:m.away_team || m.guest || '客队',league:m.league || '未知联赛',tier,kickoff,state,eligible,abstain,today:matchDay === day(now),risks:riskScores(p)};
  }
  function models(p) {
    if (p.role_reports && Object.keys(p.role_reports).length) {
      const labels = {market_history:'GPT 盘口与历史分析',context_risk:'GPT 近况与风险分析',final:'GPT 终审'};
      return Object.entries(labels).map(([role,label]) => {
        const entry = p.role_reports[role] || {}, call = entry.status || {};
        const valid = call.ok === true && call.row_status === 'ok';
        return {name:'gpt',label,role,final:role==='final',single:false,call,
                score:valid ? entry.report?.predicted_score : null,
                analysis:valid ? entry.report?.reason : null,
                gaps:entry.evidence_gaps || entry.report?.data_quality?.missing || []};
      });
    }
    // Read-only compatibility for immutable snapshots produced before v25.
    return ['gpt','grok','gemini'].map(name => {
      const st = p.ai_call_status?.[name] || {};
      const call = st.single_pass || st.final || st.phase1;
      const final = Boolean(st.final);
      const single = Boolean(st.single_pass);
      const analysis = p[name+'_analysis'];
      const valid = call?.ok === true && call.row_status !== 'abstain' && !(single && p.final_direction === 'abstain');
      const score = valid ? (single ? p.predicted_score : p[name+'_score']) || null : null;
      return {name,single,final,score,analysis:valid ? analysis : null,call};
    });
  }
  function renderModels(p) {
    return '<div class="model-grid">' + models(p).map(m => `<section class="model-card"><h3>${esc(m.label || m.name.toUpperCase())}</h3><p>${m.role ? (m.final ? '综合裁决' : '独立初审') : m.single ? '单模型单次分析' : m.final || m.name === 'gemini' ? '终审裁决' : m.name === 'gpt' ? '盘口与主线初审' : '独立反证与风险初审'} · ${esc(m.call?.model || '本轮未提供')}</p><strong class="model-score">${esc(m.score || '未返回可用预测')}</strong><p>${esc(m.call?.ok && m.call?.row_status === 'abstain' ? '已收到响应，本场结果不合格' : statusText(m.call?.status || 'not_called'))}${m.call?.cache_hit ? ' · 缓存命中' : ''}${m.call?.row_status === 'abstain' ? ' · 本场弃权' : ''}</p>${m.analysis ? `<p class="analysis-text">${esc(text(m.analysis))}</p>` : ''}${Array.isArray(m.gaps) && m.gaps.length ? '<p class="muted">证据缺口：'+esc(m.gaps.join('；'))+'</p>' : ''}</section>`).join('') + '</div>';
  }
  function statusText(value) {
    const labels = {timeout:'请求超时',transport_error:'传输异常',parse_failed:'响应格式不合格',output_truncated:'响应被截断',ok:'已返回',not_called:'本轮未调用',error:'请求或响应处理失败',final_referee_failed:'终审未返回合格结果，保留初审供查看',all_analysts_failed:'两份初审均未返回合格结果，终审未启动',run_call_budget_exhausted:'已达本轮调用预算',run_deadline_exhausted:'已达本轮时间上限',already_started:'比赛已开始',http_503:'接口暂不可用（http_503）',http_524:'接口响应超时（http_524）',tls_handshake_error:'接口连接握手失败',endpoint_unavailable:'接口连接故障，本轮后续请求已停止'};
    return labels[value] || value;
  }
  const factLabels = {season:'赛季',stage:'赛季阶段',round:'轮次',total_rounds:'总轮次',rank:'排名',points:'积分',played:'已赛',remaining_matches:'剩余比赛',title_gap:'争冠分差',europe_gap:'欧战分差',relegation_cushion:'保级缓冲',rest_days:'距上一场 / 天',next_match_in_days:'距下一场 / 天',rotation:'轮换证据',motivation:'战意证据',goals_for:'进球',goals_against:'失球',goal_difference:'净胜球',schedule_density:'赛程密度'};
  function factRow(k, f) {
    const v = f && typeof f === 'object' && 'value' in f ? f.value : f;
    const unknown = v === 'unknown' || !present(v) || f?.status === 'unknown';
    const translated = {early:'赛季初段',middle:'赛季中段',late:'赛季末段'};
    const source = (Array.isArray(f?.sources) ? f.sources : []).map(s => `${s.source || '未知来源'} · ${s.captured_at || '抓取时间未知'}`).join('；');
    return `<div class="fact-row"><strong>${esc(factLabels[k] || k)}</strong><span>${unknown ? '未知' : esc(translated[v] || text(v))}</span><small>${esc([f?.status,source,f?.reason].filter(Boolean).join(' · '))}</small></div>`;
  }
  function renderLeagueContext(lc) {
    if (!lc || typeof lc !== 'object') return '<p class="muted">联赛、积分与轮换证据未提供。</p>';
    const base = Object.entries(lc).filter(([k]) => ['season','stage','round','total_rounds'].includes(k)).map(([k,v]) => factRow(k,v)).join('');
    return `<div class="league-context">${base}${['home','away'].map(side => `<section><h3>${side === 'home' ? '主队' : '客队'}</h3>${Object.entries(lc[side] || {}).map(([k,v]) => factRow(k,v)).join('') || '<p>未知</p>'}</section>`).join('')}<p class="muted">${esc(lc.note || '积分差不证明战意；未知轮换不能当成既定事实。')}</p></div>`;
  }
  const fieldLabels = {...factLabels, score:'比分',prob:'模型概率（%）',probability:'模型概率（%）',logic:'依据',reason:'理由',home:'主胜',draw:'平局',away:'客胜',zero_zero:'0-0 路径',one_one:'1-1 路径',high_score_tail:'高比分风险',handicap_cover:'让球兑现',one_x_two:'胜平负',handicap:'让球',correct_score:'比分赔率',total_goals:'总进球',external_market:'外部市场',selected_cluster:'选择的比分组',why_selected_score:'选择理由',adjacent_scores_checked:'相邻比分比较',league_style:'联赛特点',team_style:'球队特点',tempo:'比赛节奏',score_shape:'比分形态',btts_likelihood:'双方进球',rotation_risk:'轮换风险',sharp_money_direction:'资金方向判断',public_money_direction:'公众倾向',evidence:'依据',bookmaker_intent:'公司报价解读',exclusion:'排除理由',available:'是否有数据',missing:'缺失信息',source:'来源',source_url:'来源地址',captured_at:'采集时间',has_conflict:'是否存在冲突',conflicts:'冲突说明',why_this_can_fail:'可能失效的条件',why_recommended:'判断依据',risk_type:'风险情景',raw_packet_quality:'原始数据质量'};
  Object.assign(fieldLabels, {result_market:'三项报价整体成本',half_full_time:'半全场',quote_count:'有效报价数',overround_pct:'倒数和超额（%）',theoretical_payout_pct:'理论返还率（%）',theoretical_hold_pct:'理论留存率（%）',note:'说明',status:'证据状态',alternative_explanations:'其他合理解释',counterevidence:'反证',confirmation_needed:'待确认信息'});
  const valueLabels = {unknown:'未知',unclear:'尚不明确',yes:'是',no:'否',high:'高',medium:'中',low:'低',home:'主队',away:'客队',draw:'平局',observed:'来源事实',derived:'根据事实计算',hypothesis:'待验证假设',no_evidence:'缺少可核验证据'};
  Object.assign(valueLabels, {official_opening:'来源确认初盘',first_observed:'首次采集报价',subsequent_observation:'后续采集报价',retrospective:'赛后补录',prematch:'赛前采集',historical_comparison:'历史案例比较'});
  Object.assign(valueLabels, {missing_api_key:'未配置数据接口密钥',fixture_not_uniquely_matched:'赛事未唯一匹配',fields_missing_or_identity_mismatch:'字段缺失或身份不一致',provider_rejected:'数据源拒绝请求',missing_verified_recent_form:'缺少可核验近期赛况',api_football:'API-Football',timeout:'请求超时'});
  Object.assign(fieldLabels, {market:'玩法',odds:'原始报价',result:'胜平负',quote_records:'报价记录数',official_opening_records:'已确认初盘记录数',market_source:'报价来源',analysis_cutoff:'分析截止时间',favorite_realized_count:'低赔方向兑现案例数',contrary_count:'低赔方向未兑现案例数'});
  Object.assign(fieldLabels, {recent_form:'近期赛况',last_30_days:'近30天',last_5:'近5场',last_10:'近10场',sample_count:'样本数',matches:'比赛明细',date_from:'起始日期',date_to:'截止日期',quote_timeline:'报价时间线',quoted_at:'来源报价时间',display_kind:'报价类型',collection_mode:'采集方式',official_opening_available:'是否取得初盘',history_coverage:'历史覆盖',result_fixtures:'可核实赛果场数',fixtures:'赛事数',complete_jingcai_history:'是否完整竞彩历史',cases:'相似案例',opening:'已确认初盘案例',observations:'历史报价案例',favorite_realized:'低赔方向是否兑现',quote_distance:'报价差异',same_season:'同赛季',same_goal_structure:'相近进球结构',reference_quotes:'历史报价',actual:'已核实赛果',period:'赛果口径',records:'记录',collection_diagnostics:'采集诊断',injuries:'伤停来源',lineups:'首发来源',confirmed_lineup:'首发已确认',result_odds:'胜平负原始报价',opponent:'对手',venue_side:'主客场',red_cards:'红牌记录',cutoff:'分析截止时间'});
  function sourceLink(value) {
    try {
      const url = new URL(value);
      if (!['http:','https:'].includes(url.protocol) || url.username || url.password) return readable(String(value));
      return `<a href="${esc(url.href)}" target="_blank" rel="noopener noreferrer">${esc(url.hostname)} ↗</a>`;
    } catch { return readable(String(value)); }
  }
  Object.assign(fieldLabels, {bookmaker:'公司', quotes:'三项报价', history:'该公司历史报价', schedule_url:'赛程来源', fixture_id:'来源赛事编号'});
  Object.assign(valueLabels, {titan007:'球探', observation:'采集时观测', fixture_unmatched:'赛事未匹配', ambiguous_fixture:'赛事匹配不唯一', odds_unavailable:'公司报价未取得', unsupported_league:'尚未核对该联赛'});
  function readable(value) {
    if (!present(value)) return '<span class="muted">未提供</span>';
    if (Array.isArray(value)) return value.length ? '<ul class="readable-list">'+value.map(v=>'<li>'+readable(v)+'</li>').join('')+'</ul>' : '<span class="muted">未记录</span>';
    if (typeof value === 'object') return '<dl class="readable-fields">'+Object.entries(value).map(([k,v])=>`<div><dt>${esc(fieldLabels[k] || k)}</dt><dd>${['source_url','schedule_url'].includes(k) && typeof v === 'string' ? sourceLink(v) : readable(v)}</dd></div>`).join('')+'</dl>';
    return `<span class="analysis-text">${esc(typeof value === 'boolean' ? (value ? '是' : '否') : valueLabels[value] || String(value))}</span>`;
  }
  function detail(title, value) {
    if (!present(value) || (typeof value === 'object' && Object.keys(value).length === 0)) return '';
    return `<section class="evidence-section"><h3>${esc(title)}</h3>${readable(value)}</section>`;
  }
  function renderReading(p) {
    const labels = [['context','赛事情境'],['goal_band','进球区间'],['market_alignment','盘口交叉'],['candidate_comparison','比分比较'],['verdict','裁决与反证']];
    const summary = p.reading_summary;
    if (!summary || !labels.some(([k])=>typeof summary[k] === 'string' && summary[k].trim())) {
      return `<p class="reading-missing">${String(p.analysis_policy || '').startsWith('score-first-') ? '本轮未返回分步摘要，以下保留原始分析。' : '旧版未记录分步摘要，以下保留原始分析。'}</p>`;
    }
    return '<ol class="reading-steps">'+labels.map(([key,label],i)=>`<li><div class="reading-step-title"><span>0${i+1}</span><h3>${label}</h3></div><p>${esc(typeof summary[key] === 'string' && summary[key].trim() ? summary[key] : '本项未记录')}</p></li>`).join('')+'</ol>';
  }
  function renderBookmakerPanel(p) {
    const a = p.market_anchor_audit;
    if (!a || typeof a !== 'object') return '';
    const od = a.total_goal_odds || {};
    const curveRows = Object.keys(od).filter(g => num(od[g]) !== null).map(g => {
      const odds = od[g];
      // 条宽按倒数（庄家定价的相对权重）归一，纯展示用
      const invs = Object.values(od).filter(v => num(v) !== null).map(v => 1/v);
      const maxInv = invs.length ? Math.max(...invs) : 1;
      const pct = Math.round((1/odds) / maxInv * 100);
      const hot = Number(g) === a.mode_goals;
      return `<div class="curve-row${hot ? ' curve-hot' : ''}"><span class="curve-g">${esc(g === '7' ? '7+' : g)}球</span><span class="curve-bar"><i style="width:${pct}%"></i></span><span class="curve-odds">${esc(odds.toFixed(2))}</span></div>`;
    }).join('');
    const tops = (a.crs_top_scores || []).map((s,i) =>
      `<span class="crs-chip${i===0 ? ' crs-top' : ''}">${esc(s.score)}<small>${esc((s.prob*100).toFixed(1))}%</small></span>`).join('');
    const mass = a.crs_direction_mass || {};
    const massRow = ['home','draw','away'].filter(k => num(mass[k]) !== null).map(k =>
      `<div><dt>${esc(valueLabels[k])}</dt><dd>${esc((mass[k]*100).toFixed(1))}%</dd></div>`).join('');
    const conflict = a.direction_conflict === true;
    const ref = p.score_refine_audit?.before_secondary || p.score_refine_audit || {};
    const cnDir = {home:'主胜',draw:'平局',away:'客胜'};
    const snipe = !p.joint_matrix_audit && ref.changed === true ? `<p class="bm-snipe">⚡ <strong>市场接管</strong>：AI 原给 <s>${esc(ref.ai_score)}</s>${p.ai_original_direction ? `（${esc(cnDir[p.ai_original_direction] || '')}）` : ''}，属低置信兜底比分，已替换为市场最看好的 <strong>${esc(ref.final_score)}</strong>${num(ref.market_prob) !== null ? ` · 市场概率 ${esc((ref.market_prob*100).toFixed(1))}%` : ''}${num(ref.ai_score_market_prob) !== null ? ` vs 原比分 ${esc((ref.ai_score_market_prob*100).toFixed(1))}%` : ''}${ref.direction_shift ? '<br><small>方向随市场改写，已降级不推荐</small>' : ''}</p>` : '';
    return `<section class="evidence-section bookmaker-panel${conflict || ref.direction_shift ? ' bm-conflict' : ''}">
      <h3>庄家定盘读解 <small>${esc(a.policy || '')}</small></h3>
      <p class="bm-reading">${esc(a.reading || '赔率结构无显著锚点')}</p>
      ${snipe}
      ${conflict ? `<p class="bm-alert">⚠ 市场最看好 <strong>${esc(a.crs_top_direction === 'home' ? '主胜' : a.crs_top_direction === 'away' ? '客胜' : '平局')} ${esc(a.crs_top_score || '')}</strong>，与本场判断方向不一致。已限制推荐等级。<br><small>${esc(a.backtest_note || '')}</small></p>` : ''}
      <div class="bm-grid">
        <div class="bm-curve"><span class="column-label">总进球报价曲线 <small>条宽=倒数权重</small></span>${curveRows || '<span class="muted">未取得总进球报价</span>'}</div>
        <div class="bm-crs">
          <span class="column-label">正确比分市场视图 <small>已报价比分内的相对权重</small></span>
          <div class="crs-chips">${tops || '<span class="muted">报价不足，无法去水</span>'}</div>
          <dl class="readable-fields bm-mass">${massRow}</dl>
          ${num(a.expected_goals) !== null ? `<p class="muted">总球均值下限（7+ 按 7） ${esc(a.expected_goals)} · 众数 ${esc(a.mode_goals)} 球${num(a.ai_score_market_prob) !== null ? ` · GPT 原比分在报价集中的权重 ${esc((a.ai_score_market_prob*100).toFixed(1))}%` : ''}</p>` : ''}
        </div>
      </div>
      <p class="muted bm-note">${esc(a.note || '')}</p>
    </section>`;
  }
  function renderCandidateMarkets(p) {
    if (!Array.isArray(p.candidate_market_paths) || !p.candidate_market_paths.length) return '';
    const labels = {home:'主胜',draw:'平',away:'客胜',home_cover:'让胜',away_cover:'让负'};
    const period = {s:'胜',p:'平',f:'负'};
    const price = n => esc(n ?? '缺报价');
    const rows = p.candidate_market_paths.map(s => {
      const halves = Object.entries(s.possible_half_full_time || {}).map(([key, n]) =>
        esc((period[key[0]] || '?') + '/' + (period[key[1]] || '?')) + ' ' + price(n));
      return '<li><strong>' + esc(s.score) + '</strong> · ' + esc((s.roles || []).join('、')) + ' · ' + esc(s.score_selection) + ' ' + price(s.selection_odds) +
        ' · ' + esc(labels[s.result]) + ' ' + price(s.result_odds) + ' · ' + esc(s.total) + ' 球 ' + price(s.total_odds) +
        ' · ' + esc(s.handicap === 'draw' ? '让平' : labels[s.handicap] || '让球未知') + ' ' + price(s.handicap_odds) +
        '<br>可行半全场 ' + halves.join('、') + '</li>';
    }).join('');
    const comparison = p.score_comparison || {};
    const shortlist = comparison.shortest_quoted_scores || [];
    const sides = comparison.one_one_evidence;
    const audit11 = sides && (p.predicted_score === '1-1' || p.gpt_score === '1-1' || comparison.zero_below_11) ?
      '<p>1–1 的进球依据（近 30 天，最近十场中同主客场） · ' + ['home','away'].map(side => {
        const s = sides[side], label = side === 'home' ? '主队在主场' : '客队在客场';
        return label + (s?.n ? '：' + esc(s.n) + ' 场，进过球 ' + esc(s.scored) + ' 场、失过球 ' + esc(s.conceded) + ' 场' : '：无可核实样本');
      }).join('；') + '。分别核查两队的进球条件。</p>' : '';
    return '<details class="evidence-section"><summary>候选比分 · 五玩法对照</summary>' +
      (shortlist.length ? '<p>具体比分报价最低的前五项（含并列） · ' + esc(shortlist.join('、')) + '，共取得 ' +
        esc(comparison.exact_scores_quoted) + ' 项具体报价</p>' : '') + audit11 + '<ul>' + rows + '</ul></details>';
  }
  function renderLeagueReview(p) {
    const context = p.linked_markets?.previous_league_quotes;
    const profile = context?.league_review;
    if (!profile?.local || !profile.peers) return '';
    const metrics = {
      '英超': [['热门输球','lost','favorites'],['热门被逼平','held','favorites']],
      '意甲': [['平局','draw'],['0–0','nil_nil'],['1–1','one_one']],
      '西甲': [['≤2 球','small'],['0–0','nil_nil'],['≥4 球','four_plus']],
      '德甲': [['≥3 球','three_plus'],['≥4 球','four_plus'],['恰 4 球','four'],['超过 4 球','five_plus'],['7+ 球','seven_plus']],
      '荷甲': [['恰 4 球','four'],['超过 4 球','five_plus'],['5 或 6 球','five_six'],['7+ 球','seven_plus']],
      '法乙': [['≤2 球','small'],['0–0','nil_nil'],['1–1','one_one']],
      '法甲': [['平局','draw'],['≤2 球','small'],['≥4 球','four_plus']]
    };
    if (!Object.hasOwn(metrics, profile.league)) return '';
    const peers = profile.peer_leagues?.length === 5 ? '五大联赛' : '其余四联赛';
    const lines = metrics[profile.league].filter(([,field]) => field in profile.local).map(([label, field, base = 'n']) => {
      const rate = g => g[base] && Number.isInteger(g[field]) ? esc(g[field]) + '/' + esc(g[base]) : '无样本';
      const same = profile.same_combination ? ' · 本联赛同组合 ' + rate(profile.same_combination) : '';
      return '<li><strong>' + label + '</strong> · 本联赛 ' + rate(profile.local) +
        ' · ' + peers + ' ' + rate(profile.peers) + same + '</li>';
    }).join('');
    const favorite = profile.league === '英超' ? '热门限胜平负三项齐全、主胜或客胜独占最低价的比赛。' : '';
    return '<details class="evidence-section"><summary>' + esc(profile.league) + ' · 近 90 天联赛对照</summary>' +
      '<ul>' + lines + '</ul><small>' + favorite + '同来源已结算首锁 · 同组合是本联赛的子集。截止 ' +
      esc(dateTime(awareTime(context.as_of))) + '</small></details>';
  }

  function renderPriceBalance(p) {
    const prices = p.market_quotes?.total_goals || {};
    const saved = p.linked_markets?.price_profile;
    if (p.is_abstain || (!saved && ![0,4,5,6,'7+'].some(b => Number.isFinite(prices[b]) && prices[b] > 1))) return '';
    // Historical cards show only observed quotes, never an invented candidate or result.
    const limits = {'0':11,'4':5.25,'5':10,'6':13,'7+':23};
    const comparison = Object.entries(limits).map(([k,limit]) => {
      const v = prices[k];
      return k + ' 球 ' + (Number.isFinite(v) && v > 1 ? esc(v) + (v < limit ? ' ＜ ' : ' ≥ ') + limit : '缺报价');
    }).join(' · ');
    if (!saved) {
      const label = p.linked_markets?.goal_anchors ? '原四档记录与 5 球历史报价' : '按原报价回看';
      return '<details class="evidence-section"><summary>五档报价 · ' + label + '</summary><p>' +
        comparison + '</p><small>原记录未运行五档比较，保留当时的比分和排名。</small></details>';
    }
    const signals = saved;
    const review = p.linked_markets?.previous_league_quotes?.price_groups_review || {};
    const audit = p.score_scenarios?.price_balance;
    const choice = audit?.candidate;
    const zones = {below:'低于观察区间',near:'区间内',above:'高于观察区间',off:'未触发'};
    const rows = ['0','4','5'].map(band => {
      const zone = signals.zones?.[band];
      const group = review[band]?.[zone];
      const stats = group?.n ? '，同联赛同价段恰好 ' + band + ' 球 ' + esc(group.exact) + '/' + esc(group.n) : '，缺同价段赛果';
      const bounds = signals.windows?.[band];
      return '<li>' + band + ' 球 ' + esc(prices[band] ?? '缺报价') + ' · ' +
        (Array.isArray(bounds) ? esc(bounds.join('–')) + ' ' : '') + esc(zones[zone] || '未知') + stats + '</li>';
    }).join('');
    const tail = review['7+']?.[signals.tail];
    const ranges = {lt13:'低于 13', '13to23':'13 至不足 23', ge23:'至少 23'};
    const history = audit?.history;
    const flags = signals.flags || {};
    const conflict = flags['0'] && ['4','5','6','7+'].some(k => flags[k]);
    const gap = signals.complete === false ? '总进球报价不全，保留原排名。' :
      conflict ? '低球与高球信号冲突，保留原排名。' : p.score_scenarios?.handicap_comparison ? '已列出深让对照，保留原排名。' : '本场未产生新的比较比分。';
    const status = !choice ? '' : audit.promoted ? '已升主线' : audit.before?.includes(choice.score) ? '已在原候选中' :
      audit.after?.includes(choice.score) ? '替换末位 ' + (audit.before?.at(-1) || '') : '仅作赛前对照，未列入前三';
    const shapes = {balanced:'主客报价接近',favorite:'一方明显占优',moderate:'主客报价有差距'};
    const detail = !choice ? gap : '原主线 ' + esc(audit.baseline) + ' · ' + esc(shapes[choice.shape] || '强弱待核实') +
      '<br><strong>' + esc(choice.score) + '</strong> · 比分报价 ' + esc(choice.quoted_odds ?? '未知') + ' · ' + esc(choice.reason) +
      (history?.samples ? '<br>此前同类比分首锁 ' + esc(history.samples) + ' 场，若改主线可救回 ' + esc(history.gained) +
        ' 场、丢掉 ' + esc(history.lost) + ' 场。' : ' 暂无同类比分前向结算。');
    return '<details class="evidence-section"><summary>五档报价与比分取舍 · ' +
      (choice ? esc(choice.score) + ' ' + esc(status) : '保留原排名') + '</summary>' +
      '<p>' + detail + '</p><p>' + comparison + '</p><ul>' + rows + '</ul><p>7+ ' + esc(ranges[signals.tail] || '缺报价') +
      ' · 同价段 ' + (tail?.n ? '5 或 6 球 ' +
      esc(tail.five_six) + '/' + esc(tail.n) + '，至少 7 球 ' + esc(tail.seven_plus) + '/' + esc(tail.n) : '无同联赛样本') + '</p></details>';
  }

  function renderGoalAnchors(p, settled) {
    const saved = p.linked_markets?.goal_anchors;
    const audit = saved || settled?.linked_markets?.goal_anchors;
    const prices = audit?.prices || p.market_quotes?.total_goals;
    if (!prices) return '';
    const limits = audit?.limits || {'0':11,'4':5.25,'6':13,'7+':23};
    const history = p.linked_markets?.previous_league_quotes?.anchor_review;
    const ranges = {'0':'≤2','4':'≥4','6':'≥6','7+':'≥7'};
    const active = [], missing = [];
    const rows = Object.keys(ranges).map(band => {
      const price = prices[band], limit = limits[band];
      const valid = Number.isFinite(price) && price > 1 && Number.isFinite(limit);
      const on = valid && price < limit;
      if (!valid) missing.push(band);
      if (on) active.push(band);
      const pair = history?.bands?.[band];
      const rate = (arm, field) => arm?.n ? esc(arm[field]) + '/' + esc(arm.n) : '无样本';
      const comparison = field => rate(pair.on,field) + ' 对 ' + rate(pair.off,field);
      const detail = !pair ? '' : '<br>总球' + ranges[band] + '：' + comparison('range') +
        (band === '7+' ? '' : '；恰好 ' + band + ' 球：' + comparison('exact'));
      return '<li><strong>' + band + ' 球</strong> · ' + (valid ? esc(price) + ' 倍，' +
        (on ? '低于 ' : '不低于 ') + esc(limit) : '缺报价') + detail + '</li>';
    }).join('');
    const key = active.join('/') || 'none';
    const group = !missing.length && history?.combinations?.[key];
    const label = missing.length ? '报价不全' : active.length ? active.join('、') + ' 触发' : '均未触发';
    const note = group?.n ? '同组合 ' + esc(group.n) + ' 场，≤2 球 ' + esc(group.under_2_5) +
      ' 场，≥4 球 ' + esc(group.four_plus) + ' 场，≥6 球 ' + esc(group.six_plus) +
      ' 场，7+ 球 ' + esc(group.seven_plus) + ' 场。' : '';
    return '<details class="evidence-section"><summary>总进球四锚点 · ' + label + '</summary>' +
      (!saved ? '<p>按原报价回看，原预测未使用本规则。</p>' : '') +
      (history ? '<p>同来源同联赛 · 触发组 对 未触发组（命中场次/已结算场次）</p>' : '') +
      '<ul>' + rows + '</ul><p>' + note + '同一报价曲线只计一次。7+ 包含所有至少 7 球的比分。</p></details>';
  }

  function renderMarketWatch(p, settled) {
    // Keep the market panel on the displayed prediction's quote timestamp.
    const audit = p.linked_markets?.watch_bands?.length || p.linked_markets?.price_profile ? p.linked_markets : settled?.linked_markets;
    if (!audit?.watch_bands?.length) return '';
    const direction = {home:'主胜',away:'客胜',draw:'平局'};
    const handicap = {home_cover:'让胜',away_cover:'让负',draw:'让平'};
    const lines = audit.watch_bands.map(band => {
      const low = band === '0' && audit.zero_below_11;
      const paths = band === '7+' ? audit.seven_plus_paths : low?.under_2_5_paths || audit.draw_paths;
      const zero = band === '0' && (audit.previous_league_quotes?.bands?.['0']?.zero_price_review ??
        p.linked_markets?.previous_league_quotes?.bands?.['0']?.zero_price_review);
      const samples = !zero ? '' : '<p>同来源同联赛已结算 · ' + ['<11','>=11','=9','=10.5'].map(key => {
        const g = zero[key];
        return '零球 ' + esc(key) + (g?.n ? '：总球≤2 ' + esc(g.under_2_5) + '/' + esc(g.n) +
          '，0–0 ' + esc(g.nil_nil) + '/' + esc(g.n) : '：无样本');
      }).join('；') + '。恰 9 和 10.5 是低于 11 组的子集。</p>';
      let label = band === '7+' ? '总球报价低于 15' : '零球报价不高于 9';
      if (audit.historical_tail && audit.price_groups) {
        const tail = audit.historical_tail;
        label = band === '7+' ? '7+ 价档 ' + audit.price_groups[band] + ' · 4 月 19 日程序触发档 ' +
          tail.code_matches.map(k => k + ' 球 @' + tail.prices[k]).join('、') : '零球价档 ' + audit.price_groups[band];
      }
      if (low) label = '零球 ' + low.price + ' 倍（低于 11）· 下列为总球不超过 2 的六种比分；0–0 与零球是同一结果';
      return '<p><strong>' + esc(band === '7+' ? '7+ 球尾部' : '零球与平局') + '</strong> · ' +
        esc(label) + '</p>' + samples + '<ul>' +
        paths.map(s => '<li>' + esc(s.score) + ' · ' + esc(direction[s.result]) + ' · ' +
          esc(handicap[s.handicap] || '让球未知') + ' · 比分报价 ' + esc(s.score_odds ?? '未取得') + '</li>').join('') + '</ul>';
    }).join('');
    const origin = audit === p.linked_markets ? '页面快照' : '首次锁档';
    return '<details class="evidence-section"><summary>跨玩法核对 · 报价观察 · '+origin+'</summary>' + lines + '</details>';
  }

  const handicapLabel = {home_cover:'让胜', draw:'让平', away_cover:'让负'};
  function resultLabel(score) {
    if (!canonicalScore(score)) return '';
    const [home,away] = canonicalScore(score).split('-').map(Number);
    return home > away ? '胜' : home < away ? '负' : '平';
  }
  function rankedResult(main, items, actual) {
    const first = canonicalScore(main);
    const choices = Array.isArray(items) ? items.slice(0,3).map(v=>canonicalScore(v?.score ?? v)) : [];
    const ranked = [...new Set([first,...choices].filter(Boolean))].slice(0,3);
    const index = ranked.indexOf(actual);
    const label = !first ? '缺主线' : index === 0 ? '主线命中' : index > 0 ? '第 '+(index+1)+' 位命中' :
      ranked.length === 3 ? '前三未中' : '已列未中';
    return {first, ranked, index, label};
  }
  function settledRow(m) {
    const g = m.settled, actual = canonicalScore(g?.actual_score);
    if (!actual) return null;
    const half = canonicalScore(g.half_time_score);
    const lock = rankedResult(g.primary,g.ranked_alternatives,actual);
    const current = m.abstain ? rankedResult(null,[],actual) : rankedResult(m.p.predicted_score,m.p.top3,actual);
    const chosen = items=>Array.isArray(items) && items.some(v=>canonicalScore(v?.score ?? v)===actual);
    const comparison = Array.isArray(m.p.referee_comparisons) && m.p.referee_comparisons.some(c=>chosen(c?.alternatives));
    const attribution = m.abstain || current.index>=0 ? '' :
      chosen(m.p.risk_score_candidates) ? '风险栏命中' :
      canonicalScore(m.p.score_scenarios?.challenger?.score)===actual ? '正式备选命中' :
      comparison ? '仅报价对照' : '';
    const change = lock.first && current.first && lock.first !== current.first;
    const right = score=>resultLabel(score)===resultLabel(actual);
    const note = !change ? '' : lock.index === 0 ? '改判丢失比分' : current.index === 0 ? '改判命中比分' :
      right(lock.first) !== right(current.first) ? (right(current.first) ? '改对方向' : '改错方向') : '主线变更';
    const line = g.home_handicap;
    const handicap = Number.isInteger(line) && handicapLabel[g.handicap_result] ? (line>0?'+':'')+line+' '+handicapLabel[g.handicap_result] : '让球未知';
    return {m,actual,half,lock,current,note,attribution,handicap,halfFull:half ? resultLabel(half)+resultLabel(actual) : '—'};
  }
  function renderRound(rows) {
    const games = rows.map(settledRow).filter(Boolean);
    if (!games.length) return '';
    const pair = games.filter(g=>g.lock.first && g.current.first && !g.m.abstain);
    const hits = (key, test)=>pair.filter(g=>test(g[key],g.actual)).length;
    const summary = (key,title)=>'<div><strong>'+title+'</strong><span>主线 '+hits(key,r=>r.index===0)+'/'+pair.length+
      '</span><span>方向 '+hits(key,(r,a)=>resultLabel(r.first)===resultLabel(a))+'/'+pair.length+
      '</span><span>前三覆盖 '+hits(key,r=>r.index>=0)+'/'+pair.length+'</span></div>';
    const rank = r=>'<span class="round-rank '+(r.index===0?'exact':r.index>0?'placed':'')+'"><b>'+esc(r.first || '—')+'</b><small>'+esc(r.label)+'</small></span>';
    const items = games.map(g=>'<a class="round-row" href="#'+esc(g.m.key)+'"><span class="round-teams">'+esc(g.m.home)+' · '+esc(g.m.away)+
      '<small>'+esc([g.note,g.attribution].filter(Boolean).join(' · ') || g.m.league)+'</small></span><span class="round-final"><b>'+esc(g.actual)+'</b><small>半场 '+esc(g.half || '—')+'</small></span>'+
      rank(g.lock)+rank(g.current)+'<span class="round-line">'+esc(g.handicap)+'<small>半全场 '+esc(g.halfFull)+'</small></span></a>').join('');
    const directions = new Set(pair.map(g=>resultLabel(g.current.first)));
    const baseline = pair.length>1 && directions.size===1 ? '<p>可比的 '+pair.length+' 场主线全部选了'+
      ({胜:'主胜',平:'平局',负:'客胜'})[resultLabel(pair[0].current.first)]+'，这组成绩无法衡量区分胜平负的能力。</p>' : '';
    return '<section class="round-review" id="round-review"><h2>本轮赛果 <small>'+games.length+' / '+rows.length+' 场已核验</small></h2>'+
      (pair.length ? '<div class="round-totals">'+summary('lock','首次锁档')+summary('current','页面快照')+'</div>' : '')+
      '<div class="round-head"><span>比赛</span><span>90 分钟</span><span>首锁</span><span>页面快照</span><span>主队让球</span></div>'+items+
      baseline+'<p>仅比较两版均有主线的比赛。前三每场最多计一次；风险栏、正式备选与报价对照另列。点选比赛查看赛果来源。</p></section>';
  }
  function renderRefereeChecks(p) {
    const checks = p.referee_comparisons;
    if (!Array.isArray(checks) || !checks.length) return '';
    const reasons = {market_history_second:'盘口次选',market_history_risk:'盘口风险',context_risk_second:'近况次选',context_risk_risk:'近况风险',
      home_one_less:'主队少一球',away_one_less:'客队少一球',handicap_draw_shutout:'让平零封',
      nil_nil:'零球复核',reverse_shutout:'反向小胜',same_margin_open_game:'同净胜球',higher_total:'高球对照'};
    const route = a=>{
      const count = c=>c?.n ? esc(c.hits)+'/'+esc(c.n) : '未知';
      const support = ['home','away'].map(side=>{
        const v = a.venue_support?.[side];
        if (!v) return '';
        return (side==='home'?'主队':'客队')+(v.goals===0?'未进球':'至少进 '+esc(v.goals)+' 球')+' '+count(v.scored)+
          '，对手'+(v.goals===0?'零封':'相应失球')+' '+count(v.opponent_conceded);
      }).filter(Boolean).join('；');
      return '比分报价 '+esc(a.score_odds ?? '—')+' · '+esc(a.total ?? '—')+' 球 '+esc(a.total_odds ?? '—')+
        ' · '+esc(handicapLabel[a.handicap] || '让球未知')+' '+esc(a.handicap_odds ?? '—')+
        (support ? '<br><small>'+support+'</small>' : '');
    };
    const blocks = checks.map(c=>{
      if (!canonicalScore(c?.original?.score) || !Array.isArray(c.alternatives)) return '';
      const list = c.alternatives.filter(a=>canonicalScore(a?.score)).map(a=>{
        const tags = Array.isArray(a.checks) ? a.checks.map(k=>reasons[k]).filter(Boolean) : [];
        return '<li>'+esc(a.score)+' · '+esc(tags.join('、'))+' · '+route(a)+'</li>';
      }).join('');
      return '<p>初审 '+esc(c.original.score)+' · '+route(c.original)+'</p><ul>'+list+'</ul>';
    }).join('');
    return blocks ? '<details class="evidence-section"><summary>终审收到的报价对照 · 不计入候选命中</summary><p>近 30 天按主队主场、客队客场分别计数。未知表示没有可核实场次。</p>'+blocks+'</details>' : '';
  }

  function renderSettlement(g, match) {
    if (!g) return '';
    const verdict = (score, hit) => score ? esc(score) + (hit ? ' 命中' : ' 未命中') : '缺失';
    const item = settledRow(match);
    const risks = g.risk_scores || [];
    const ranges = g.linked_markets?.previous_league_quotes?.bands || {};
    const priceNotes = Object.entries(ranges).map(([band,r]) =>
      esc(band) + ' 球 ' + esc(r.odds) + (r.sample_count ? ' · 同联赛中位 ' + esc(r.median) +
      ' · 同价或更低 ' + esc(r.at_or_below) + '/' + esc(r.sample_count) : ' · 缺同联赛历史报价')).join('<br>');
    return `<section class="evidence-section"><h3>赛后复盘 · 90 分钟 ${esc(g.actual_score)}</h3>
      ${item ? '<p>半场 '+esc(item.half || '未知')+' · 半全场 '+esc(item.halfFull)+' · '+esc(item.handicap)+' · 总进球 '+esc(g.total_selection ?? '—')+'</p>' : ''}
      ${item ? '<p>首锁候选 '+esc(item.lock.ranked.join(' / '))+' · '+esc(item.lock.label)+'<br>页面候选 '+esc(item.current.ranked.join(' / '))+' · '+esc(item.current.label)+'</p>' : ''}
      <p>首次锁档主线 ${verdict(g.primary, g.primary === g.actual_score)} · GPT 原判 ${verdict(g.gpt, g.gpt === g.actual_score)}</p>
      <p>正式备选 ${verdict(g.challenger, g.challenger === g.actual_score)} · 结构化风险 ${verdict(risks.join('、'), risks.includes(g.actual_score))}</p>
      ${g.ranked_alternatives?.length ? '<p>前三候选中的次选 ' + verdict(g.ranked_alternatives.join('、'), g.ranked_alternatives.includes(g.actual_score)) + '</p>' : ''}
      ${priceNotes ? `<p>首次锁档报价 · ${priceNotes}</p>` : ''}
      <small>赛果核验于 ${esc(dateTime(awareTime(g.observed_at)))} · ${sourceLink(g.source_url)}</small></section>`;
  }

  function renderDNA(p) {
    const dna = p.team_dna_analysis;
    if (!dna) return '';
    const sides = [['主队', dna.home_dna], ['客队', dna.away_dna]].filter(([,d]) => d);
    const items = sides.map(([label, d]) => {
      const legacy = !d.profile_source;
      const hasTemplate = legacy ? d.playstyle && d.playstyle !== 'unknown' : d.profile_source === 'static_template';
      const scores = legacy ? d.signature_scores : d.template_scores_home_away;
      const template = hasTemplate ? '静态模板（' + (legacy ? '该队比分在前' : '主队比分在前') + '） ' + (scores || []).join('、') : '缺球队档案';
      const counts = Object.entries(d.recent_score_counts || {}).map(([score,n]) => score + ' × ' + n).join('、');
      const samples = legacy ? '旧版未记录同主客场样本数' : '同主客场近期样本 ' + d.recent_venue_samples + ' 场';
      return `<p>${esc(label)} · ${esc(template)}<br>${esc(samples)}${counts ? ' · ' + esc(counts) : ''}</p>`;
    });
    return `<section class="evidence-section"><h3>球队 DNA · 模板与实绩</h3>${items.join('')}</section>`;
  }

  function renderDecision(m) {
    const p = m.p, s = p.score_scenarios;
    if (!s || m.abstain) return '';
    const main = canonicalScore(p.predicted_score);
    if (!main) return '';
    const original = canonicalScore(s.gpt || p.gpt_score);
    const alternative = canonicalScore(s.secondary_review?.candidates?.referee_text?.score);
    const market = canonicalScore(p.joint_matrix_audit?.matrix_top_scores?.[0]?.score);
    const matches = original && original === main && (market ? market === main : s.matrix_agrees || s.selection === 'matrix_mode');
    const labels = {collapse_mitigation:'集中度复核 · 同方向次选',score_transition:'跨玩法复核',adaptive_lines:'多档报价与近况复核',matrix_mode:'矩阵调整',reviewed_challenger:'风险情景升主线',referee_text:'终审次选升主线',reviewed_risk:'风险次选升主线',price_balance:'报价复核调整'};
    const source = original && original !== main ? (labels[s.selection] || '发布调整') + ' · ' + original + ' → ' + main :
      s.matrix_veto ? '保留 GPT 原判 · 矩阵改平依据不足' : matches ? 'GPT 终审与矩阵同分' : original ? '保留 GPT 终审' : '原判来源未记录';
    const totals = p.market_quotes?.total_goals || {};
    const line = p.linked_markets?.home_handicap;
    const path = Array.isArray(p.candidate_market_paths) && p.candidate_market_paths.find(c=>canonicalScore(c?.score)===main);
    const goals = main.split('-').map(Number).reduce((a,b)=>a+b,0);
    const handicap = {home_cover:'让胜',draw:'让平',away_cover:'让负'}[path?.handicap];
    const summary = [goals+' 球',Number.isInteger(line) && handicap ? '主队 '+(line>0?'+':'')+line+' · '+handicap : '让球待核实'];
    const venue = p.score_comparison?.one_one_evidence;
    const sides = ['home','away'].map((key,i)=>{
      const sample = venue?.[key], count = sample?.n, next = p.next_schedule?.[key];
      const record = Number.isInteger(count) && count > 0 ? count+' 场 · 有进球 '+(sample.scored ?? '未知')+' 场 · 有失球 '+(sample.conceded ?? '未知')+' 场' : '无可核实样本';
      return `<div><small>${i ? '客队客场' : '主队主场'} · 近 30 天</small>${esc(record)}${next?.opponent ? '<small>下一场 '+esc(next.opponent)+(Number.isFinite(next.hours_after_kickoff)?' · 间隔 '+esc(next.hours_after_kickoff)+' 小时':'')+'</small>' : ''}</div>`;
    }).join('');
    const row = (label,value) => `<div><small>${esc(label)}</small><strong>${esc(value || '未列出')}</strong></div>`;
    const note = !['home','draw','away'].every(k=>num(p.market_quotes?.result?.[k])>1) ? '普通胜平负缺报 · 不补造方向报价' : '';
    const prices = [['0',11],['4',5.25],['5',10],['6',13],['7+',23]].map(([band,limit])=>{
      const price = num(totals[band]);
      return `<span class="${price>1 && price<limit?'price-on':''}"><small>${band} 球</small>${price>1?esc(price):'—'}</span>`;
    }).join('');
    const compare = s.handicap_comparison;
    const paths = Array.isArray(compare?.paths) ? compare.paths.filter(x=>canonicalScore(x?.score) && num(x.quoted_odds)>1).map(x=>esc(x.score)+' @'+esc(x.quoted_odds)).join('、') : '';
    return `<section class="decision-brief" aria-label="主线核对">
      <div class="decision-origin"><span>${esc(source)}</span><span>${esc(summary.join(' · '))}</span></div>
      <div class="decision-scores">${row('GPT 原判',original)}${row('终审点名次选',alternative)}${row('矩阵首位',market)}</div>
      <div class="decision-prices" aria-label="总进球报价">${prices}</div>
      ${s.challenger?.score ? '<p class="comparison-note">正式备选 '+esc(canonicalScore(s.challenger.score) || '待核实')+' · '+esc(s.challenger.kind || '单独核验')+'</p>' : ''}
      <div class="decision-venue">${sides}</div>
      ${note?'<p>'+esc(note)+'</p>':''}
      ${paths?'<p>深让对照 · '+paths+'。'+esc(compare.reason)+'</p>':''}
    </section>`;
  }

  function renderModelStamp(run,rows) {
    const batches = Array.isArray(run.batches) && run.batches.length ? run.batches : rows.flatMap(m=>Object.values(m.p?.role_reports || {}).map(v=>v?.status));
    const used = batches.filter(b=>b?.ok && b.model && (!b.ai_name || b.ai_name==='gpt'));
    if (!used.length) return '';
    const requested = [...new Set(used.map(b=>b.model))].join(' / ');
    const replies = used.filter(b=>b.response_model);
    const models = [...new Set(replies.map(b=>b.response_model))].join(' / ');
    const result = models ? '接口回传 '+models+'（'+replies.length+'/'+used.length+'）' : '接口未记录回传型号';
    const label = run.mock_mode ? '模拟请求' : used.every(b=>b.cache_hit) ? '缓存记录模型' : '本轮请求模型';
    const different = replies.some(b=>b.response_model !== b.model);
    return `<p class="model-stamp">${label} <b>${esc(requested)}</b> · ${esc(result)}${different?' · 请求与回传型号不同':''}</p>`;
  }

  function renderScenarios(p) {
    const s = p.score_scenarios;
    if (!s || p.is_abstain) return '';
    const c = s.challenger;
    const origin = {score_transition:'跨玩法复核',adaptive_lines:'多档报价与近况复核',gpt:'GPT 终审',matrix_mode:'矩阵首选',reviewed_challenger:'逆向或高球候选升为主线',referee_text:'终审副选升为主线',reviewed_risk:'风险备选升为主线',price_balance:'报价复核调整'};
    const review = s.secondary_review;
    origin.price_balance = '报价候选经前向核验升为主线';
    const methods = {referee_text:'终审点名的次选',reviewed_risk:'终审与矩阵都保留的风险比分'};
    const comparisons = Object.entries(review?.candidates || {}).map(([key,candidate]) => {
      const counts = review.counts?.[key];
      const track = counts ? `同场比较 ${esc(counts.samples)} 场，换对 ${esc(counts.gained)}、换错 ${esc(counts.lost)}` : '缺少可比较的已结算锁档';
      return `<p>${esc(methods[key] || key)} <strong>${esc(candidate.score)}</strong> · ${esc(candidate.reason)}<br><small>${track}</small></p>`;
    }).join('');
    const selected = review?.candidates?.[review.selected_method];
    return `<section class="evidence-section"><h3>赛前比分情景</h3>
      <p>主线 <strong>${esc(s.primary)}</strong> · ${esc((s.matrix_agrees || s.selection === 'matrix_mode') && !s.matrix_veto && s.gpt === s.primary ? 'GPT 终审与矩阵同分' : origin[s.selection] || 'GPT 终审')}${s.gpt ? ' · GPT 原判 ' + esc(s.gpt) : ''}</p>
      ${selected ? `<p>原主线 ${esc(review.baseline)} → ${esc(selected.score)} · ${esc(selected.reason)}</p>` : ''}
      ${comparisons ? `<details><summary>副选升主线核验</summary>${comparisons}</details>` : ''}
      ${c ? `<p>${esc(c.kind)}备选 <strong>${esc(c.score)}</strong> · 体彩比分报价 ${esc(c.quoted_odds)}</p>
        <p>${c.reviewed === true ? '终审风险候选' : c.reviewed === false ? '仅矩阵选出' : '备选依据'} · ${esc(c.trigger)}</p><small>${esc(c.invalidation)}</small>` : s.status === 'promoted_challenger' ? '<p>原备选已列为主线。</p>' : '<p>未生成矩阵对照，终审次选单独列出。</p>'}</section>`;
  }
  function renderJointMatrix(p) {
    const j = p.joint_matrix_audit;
    if (!j || typeof j !== 'object') return '';
    const cn = {home:'主胜',draw:'平局',away:'客胜'};
    const dp = j.matrix_direction_probs || {};
    const tops = j.matrix_top_scores || [];
    const probOf = {};
    for (const t of tops) probOf[t.score] = t.prob;
    const maxP = tops.length ? tops[0].prob : 1;
    const axes = Array.from({length: 8}, (_, i) => i);
    const grid = axes.map(h => '<tr><th>'+h+'</th>' + axes.map(a => {
      const key = h+'-'+a, pr = num(j.matrix?.[h]?.[a]) ?? num(probOf[key]);
      if (pr === null) return '<td title="未记录">—</td>';
      const lv = pr <= 0 ? 0 : Math.min(4, Math.ceil(pr / maxP * 4));
      const cur = p.predicted_score === key;
      return '<td class="jm-c jm-l'+lv+(cur?' jm-cur':'')+'" title="'+esc(key+' '+(pr*100).toFixed(1)+'%')+'">'
             + (pr > 0.02 ? Math.round(pr*100) : '') + '</td>';
    }).join('') + '</tr>').join('');
    const curve = j.matrix_total_goals_curve || {};
    const cmax = Math.max(...Object.values(curve).map(Number).filter(Number.isFinite), 0.0001);
    const bars = Object.keys(curve).map(g =>
      '<div class="jm-row"><span class="jm-g">'+esc(g==='7'?'7+':g)+'</span>'
      + '<span class="jm-bar"><i style="width:'+Math.round(curve[g]/cmax*100)+'%"></i></span>'
      + '<span class="jm-p">'+esc((curve[g]*100).toFixed(0))+'%</span></div>').join('');
    const low = j.coherence_grade === 'low';
    const resid = j.residuals || {};
    const residTxt = Object.keys(resid).map(k => esc(k)+' '+esc(Number(resid[k]).toFixed(3))).join(' · ');
    const ref = p.score_refine_audit?.before_secondary || p.score_refine_audit || {};
    const snipe = ref.changed === true
      ? '<p class="jm-snipe">⚡ <strong>矩阵接管</strong>：AI 原给 <s>'+esc(ref.ai_score)+'</s>'
        + (p.ai_original_direction ? '（'+esc(cn[p.ai_original_direction]||'')+'）' : '')
        + '，矩阵选出 <strong>'+esc(ref.final_score)+'</strong>'
        + (num(ref.market_prob)!==null ? ' · 矩阵概率 '+esc((ref.market_prob*100).toFixed(1))+'%' : '')
        + (ref.direction_shift ? '<br><small>方向随矩阵改写，已降级不推荐</small>' : '')
        + '</p>'
      : '';
    return '<section class="evidence-section joint-panel'+(low?' jm-lowcoh':'')+'">'
      + '<h3>庄家联合比分矩阵 <small>'+esc(j.matrix_policy||'')+'</small></h3>'
      + '<p class="jm-lead">把 '+esc((j.markets_used||[]).join(' / '))+' 合并拟合为 8×8 比分分布。缺少“其他”报价时，未报价的比分仍保留模型权重。</p>'
      + snipe
      + '<p class="jm-coh'+(low?' jm-warn':'')+'">'+(low?'⚠ ':'✓ ')
      + '玩法自洽度 <strong>'+esc(j.coherence_grade==='low'?'高度一致':'存在张力')+'</strong>'
      + '（不自洽度 '+esc(Number(j.incoherence).toFixed(3))+'）<br><small>'+esc(j.coherence_note||'')+'</small></p>'
      + '<div class="jm-grid">'
      + '<div><span class="column-label">比分概率矩阵 <small>行=主队 列=客队 %</small></span>'
      + '<table class="jm-table"><tr><th></th>'+axes.map(i=>'<th>'+i+'</th>').join('')+'</tr>'+grid+'</table></div>'
      + '<div><span class="column-label">反解后总进球分布</span>'+bars
      + '<dl class="readable-fields bm-mass">'
      + ['home','draw','away'].filter(k=>num(dp[k])!==null).map(k=>'<div><dt>'+esc(cn[k])+'</dt><dd>'+esc((dp[k]*100).toFixed(1))+'%</dd></div>').join('')
      + '</dl>'
      + '<p class="muted">期望总球 '+esc(j.matrix_expected_goals)+' · BTTS '+esc((j.matrix_btts_prob*100).toFixed(0))+'%'
      + (j.lambda ? ' · λ '+esc(j.lambda[0])+'/'+esc(j.lambda[1]) : '')
      + (j.handicap_line!==null&&j.handicap_line!==undefined ? ' · 让球 '+esc(j.handicap_line) : '')+'</p></div>'
      + '</div>'
      + '<p class="muted bm-note">各玩法拟合残差：'+residTxt+'　|　'+esc(j.backtest||'')+'</p>'
      + '</section>';
  }
  function renderWatchlist(rows) {
    const selected = rows.filter(m=>m.eligible).sort((a,b)=>'SAB'.indexOf(a.tier)-'SAB'.indexOf(b.tier)).slice(0,4);
    return '<div class="watchlist-heading"><div><p class="eyebrow">MATCH FOCUS</p><h2>赛前关注</h2></div><p>依据完整度与行动状态筛选 · 最多四场</p></div>'+(selected.length ? '<div class="featured-grid">'+selected.map(m=>`<a class="featured-card" href="#${m.key}"><div><span>${esc(m.league)}</span><span class="badge tier-${esc(m.tier)}">${esc(m.tier)} 级</span></div><p>${esc(m.home)} <span>vs</span> ${esc(m.away)}</p><strong>${esc(mainSignal(m.p).value)}</strong><small>${esc(m.p.recommendation?.why_recommended || m.p.reason || '完整依据见下方分析')}</small><span class="featured-link">查看赛前分析 ↗</span></a>`).join('')+'</div>' : '<div class="focus-empty"><strong>暂无当前可关注比赛</strong><p>当前筛选范围内，尚无同时满足赛前时点、证据和行动条件的比赛。完整分析继续保留在下方。</p></div>');
  }
  function pathSummary(paths) {
    if (!paths?.home || !paths?.away) return '';
    const count=x=>x?.n && Number.isInteger(x.hits)?x.hits+'/'+x.n:'未知';
    return '<br><small>'+esc(['home','away'].map(side=>{
      const x=paths[side], title=side==='home'?'主队':'客队';
      return title+(x.target===0?'未进球':'至少进 '+x.target+' 球')+'：本方 '+count(x.attack)+'，对手'+(x.target===0?'零封 ':'失球 ')+count(x.against);
    }).join('；'))+'</small>';
  }

  function observedBook(b, label) {
    if (b?.source!=='espn' || b.kind!=='observation' || !b.spreads || !b.totals || !b.h2h) return '';
    const pairs=[b.h2h.home,b.h2h.draw,b.h2h.away,b.spreads.point,b.spreads.home,b.spreads.away,b.totals.point,b.totals.over,b.totals.under];
    if (!pairs.every(Number.isFinite)) return '';
    const [h,d,a,line,home,away,n,over,under]=pairs;
    return '<details class="observed-book"><summary>'+esc(label+' · '+b.book+' · 主队 '+(line>0?'+':'')+line+' / 总球 '+n)+'</summary><div class="lines-body">'+
      '<p>'+esc('胜 / 平 / 负　'+[h,d,a].join(' / '))+'</p><p>'+esc('让球主 / 客　'+home+' / '+away+'　　大 / 小　'+over+' / '+under)+'</p>'+
      '<p>十进制赔率 · ESPN 采集于 '+esc(dateTime(awareTime(b.captured_at)))+' · '+sourceLink(b.source_url)+'</p>'+
      '<p>公司报价更新时间未知。只作对照，不代表竞彩初盘或最终收盘。</p></div></details>';
  }

  function renderSources(p,table) {
    const other=p.official_comparison, source=p.market_source||{};
    const time=t=>esc(dateTime(awareTime(t)));
    const parts=[];
    const xi=p.fixture_details?.espn_lineups;
    parts.push(observedBook(p.market_lens?.observed_book,'赛前公司报价'));
    if (xi?.source==='espn' && ['home','away'].every(k=>Array.isArray(xi[k]?.players) && xi[k].players.length===11)) {
      parts.push('<details class="espn-xi"><summary>ESPN 双方首发 · 各 11 人</summary><div class="lines-body">'+
        ['home','away'].map(k=>'<p><b>'+esc((k==='home'?'主队':'客队')+' '+(xi[k].formation||''))+'</b>　'+esc(xi[k].players.map(p=>p?.name).join('、'))+'</p>').join('')+
        '<p>采集于 '+time(xi.captured_at)+' · '+sourceLink(xi.source_url)+'</p></div></details>');
    }
    if (source.source==='sporttery') parts.push('<p>体彩在售补齐 · '+time(source.captured_at)+' · '+sourceLink(source.source_url)+'</p>'+detail('各玩法报价时间',source.market_timestamps));
    if (other?.source==='sporttery') {
      const n=Object.values(other.differences||{}).filter(Number.isInteger).reduce((a,b)=>a+b,0);
      parts.push('<p>体彩同场核对 · '+time(other.captured_at)+' · '+sourceLink(other.source_url)+' · '+
        esc(other.line_changed?'让球值不同，暂停自动改分和精选':n+' 项报价与原采集不同，两个时点不重复计票')+'</p>'+
        detail('核对报价与时间',{prices:other.prices,market_timestamps:other.market_timestamps}));
    }
    if (table?.source==='espn') parts.push('<p>ESPN 同赛事积分榜 · '+esc(table.season)+' 赛季 · '+time(table.captured_at)+' · '+sourceLink(table.source_url)+'</p>');
    return parts.join('');
  }

  function mainSignal(p) {
    if (p.score_display !== false) return {label:'主线比分', value:p.predicted_score};
    if (p.primary_signal === 'handicap') {
      const line = p.linked_markets?.home_handicap;
      const path = Array.isArray(p.candidate_market_paths) && p.candidate_market_paths.find(x=>x?.score===p.predicted_score);
      const result = {home_cover:'让胜',draw:'让平',away_cover:'让负'}[path?.handicap];
      if (Number.isInteger(line) && result) return {label:'主队让球 '+(line>0?'+':'')+line, value:result};
    }
    return {label:'胜平负方向', value:({home:'主胜',draw:'平局',away:'客胜'})[p.final_direction] || '方向待核'};
  }

  function renderContest(p,secondary,risk) {
    if (p.is_abstain || !canonicalScore(p.predicted_score)) return '';
    const lens=p.market_lens||{}, publicView=lens.public, ext=lens.external;
    const firstRisk=risk.find(x=>!secondary.some(c=>c.score===x.score));
    const slots=[['主选',p.predicted_score],['第二比分',secondary[0]?.score],['第三比分',secondary[1]?.score],['前三外风险',firstRisk?.score]];
    const trio=o=>['home','draw','away'].map(k=>o?.[k]??'—').join(' / ');
    const lines=Array.isArray(lens.asian)?lens.asian:[];
    const notes=[publicView?.tracks_price?'投票与报价份额相差不超过 1 个百分点，不能重复计票。':'投票不代表投注额。',publicView?'投票占比（%） '+trio(publicView.vote_pct)+'，与本地报价份额相差（百分点） '+trio(publicView.gap_pp):'没有完整投票样本',
      ext?'外部 '+ext.books+' 家 · '+ext.source+' · 凯利相对指数 '+trio(ext.kelly_index):'外部公司样本不足，凯利相对指数缺失',
      lines.length?'同公司亚让与大小球 '+lines.length+' 组':lens.observed_book?'另有同公司让球与大小球观测，缺报价更新时间':'缺同公司亚让与大小球',
      ...lines.map(b=>b?.book+' · 主队 '+b?.spreads?.point+'（主 / 客 '+b?.spreads?.home+' / '+b?.spreads?.away+'），总球 '+b?.totals?.point+'（大 / 小 '+b?.totals?.over+' / '+b?.totals?.under+'）')];
    const lensDetails=lens.meaning?'<details class="review-fold"><summary>球迷投票、公司报价与亚盘 · 主 / 平 / 客</summary>'+notes.map(n=>'<p>'+esc(n)+'</p>').join('')+'<p>'+esc(lens.meaning)+'</p></details>':'';
    return '<div class="rank36">'+slots.map(([name,score])=>'<div><small>'+name+'</small><strong>'+esc(canonicalScore(score)||'—')+'</strong></div>').join('')+'</div>'+lensDetails;
  }

  function renderPaths(p) {
    const review=p.path_review, pressure=p.goal_pressure;
    if (!review || !pressure || p.is_abstain || p.analysis_policy!=='score-first-v37') return '';
    const range=pressure.goal_range, first=review.first||{};
    const label=({linked:'4、5、6、7+ 四档齐低',near:'4、5 球低，尾部未齐',other:'四五球未同时触线'})[pressure.band];
    const pct=n=>Number.isFinite(n)?(100*n).toFixed(1)+'%':'—';
    const sample=pressure.history, fragments=p.known_form?.teams||{};
    const risks=[];
    if (review.range_conflict) risks.push('主选落在 '+review.score_range+' 球段，'+(canonicalScore(review.range_alternative)?'区间内已有候选 '+review.range_alternative:'候选没有覆盖首段'));
    if (review.tail_gap) risks.push('四档齐低，但候选未覆盖五球以上');
    if (review.tail_only_in_risk) risks.push('四档齐低，五球以上只在风险栏，未进前三');
    if (review.low_gap) risks.push('零球低于 11，候选未列 0-0');
    const parts=['home','away'].map(k=>{
      const name=k==='home'?'主队':'客队', records=fragments[k];
      if (!Array.isArray(records)||!records.length) return '';
      return '<p>'+esc(name+' · 同联赛片段 '+records.length+' 场（非完整战绩）')+'</p>'+records.slice(0,5).map(v=>'<p>'+esc(String(v?.kickoff_at||'').slice(0,10)+' UTC · '+(v?.venue==='home'?'主场':'客场')+' 对 '+v?.opponent+' · 本队进 '+v?.goals_for+' 失 '+v?.goals_against)+'</p>').join('');
    }).join('');
    const roles=['market_history','context_risk'].map((k,i)=>(i?'近况':'盘口')+' '+(canonicalScore(first[k])||'缺失'));
    const headline=range?.label?'总球区间 '+range.label+' 球':'总球区间待核';
    const ladder=range?.weights?['0-2','3-4','5+'].map(k=>'<div'+(range.label===k?' class="leading"':'')+'><small>'+esc(k)+' 球</small><strong>'+pct(range.weights[k])+'</strong></div>').join(''):'';
    const notices=[label,pressure.zero?'零球触线':'',...risks].filter(Boolean);
    const statement=pressure.status==='ready'?'报价权重，非胜率。最高两档相差 '+range?.gap_pp+' 个百分点。':'来源或八档总球报价不完整。';
    const notes=sample?.n?'近 90 天同源同组 '+sample.n+' 场，4+ 球 '+sample.high+' 场，其中 7+ 球 '+sample.seven+' 场；0–2 球 '+sample.low+' 场。':'暂无同源同组的已核赛果。';
    return '<section class="paths37"><div class="path-title"><b>'+esc(headline)+'</b><span>'+esc('主队净胜差 '+(review.margin>0?'+':'')+review.margin+' · 候选最高 '+review.ceiling+' 球')+'</span></div>'+
      (ladder?'<div class="range37">'+ladder+'</div>':'')+'<p>'+esc(statement)+'</p>'+
      (notices.length?'<p class="path-alert">'+esc(notices.join(' · '))+'</p>':'')+
      '<details><summary>'+esc(roles.join(' / ')+' · '+(review.opposing?.length?'有反向意见':'查看样本'))+'</summary><p>'+esc(notes)+'</p>'+
      '<p>筛查线：0 球 &lt; 11，4 球 &lt; 5.25，5 球 &lt; 10，6 球 &lt; 13，7+ &lt; 23。同一条报价曲线，不重复计票。</p>'+parts+
      (parts?'<p><a href="https://github.com/Bosun4/88/tree/main/reports">核对历史赛果来源</a> · 仅补充缺失侧，不并入近 30 天同场地分母。</p>':'')+'</details></section>';
  }

  function renderGate(p) {
    const trace=p.gate_trace, note=p.collapse_mitigation;
    if (!trace && !note && !p.partial_panel && !p.cache_hit) return '';
    const log=Array.isArray(p.gate_log) ? p.gate_log : [];
    const messages=[];
    if (trace) messages.push((trace.recommend_gate_pass?'通过推荐检查':'仅分析')+' · '+(trace.final_tier||'未分')+' 级');
    if (p.partial_panel) messages.push('仅一组初审可用');
    if (p.cache_hit) messages.push('使用了缓存');
    if (note) messages.push('原比分 '+note.original+' 占 '+note.count+'/'+note.sample+(note.replacement?'，改用同方向次选 '+note.replacement:'，保留原判待复核'));
    return '<details class="review-fold"><summary>'+esc(messages.join(' · '))+'</summary>'+
      log.filter(x=>x && typeof x==='object').map(x=>'<p>'+esc(x.gate+' · '+x.reason+(x.max_tier?' · 最高 '+x.max_tier+' 级':''))+'</p>').join('')+
      (p.score_display===false && !p.is_abstain?'<p>供复核的原始记录 · 比分 '+esc(p.predicted_score)+'</p>':'')+'</details>';
  }

  function renderTransition(p) {
    const a=p.score_scenarios?.transition_review;
    if (!['score-transition-v32','score-transition-v33','score-transition-v34','score-transition-v36','score-transition-v37'].includes(a?.version) || p.is_abstain) return '';
    const changed=a.action==='promote' && canonicalScore(a.chosen)===canonicalScore(p.predicted_score);
    const items=Array.isArray(a.comparisons)?a.comparisons:[];
    const title=p.collapse_mitigation?.replacement?'集中度检查前的主线 · '+a.baseline:changed?a.origin+'升为主线 · '+a.baseline+' → '+a.chosen:'保留主线 · '+a.baseline;
    const books=Array.isArray(a.asian_books)?a.asian_books.join('、'):'';
    const rows=items.map(c=>{
      const price=c.quote?c.selection+' @ '+c.quote:'缺少对应报价';
      const decision=c.blocked || (c.score===a.chosen?'已采用':'同组比较后未选');
      return '<p><b>'+esc(c.score)+'</b> · '+esc([price,c.total+' 球',c.handicap+' @ '+c.handicap_odds,decision].join(' · '))+
        (c.reason?'<br><small>'+esc(c.reason)+'</small>':'')+
        pathSummary(c.paths)+(c.trigger?'<br><small>原条件：'+esc(c.trigger)+'</small>':'')+'</p>';
    }).join('');
    const shape=a.reviewed && Number.isFinite(a.weight_0_2) && Number.isFinite(a.weight_4_plus)
      ? '<p>报价权重 · 0–2 球 '+(100*a.weight_0_2).toFixed(1)+'%　4+ 球 '+(100*a.weight_4_plus).toFixed(1)+'% · 不是赛果概率</p>':'';
    const cautions=a.cautions?['home','away'].map(side=>{
      const x=a.cautions[side]||{};
      return (side==='home'?'主队':'客队')+'：'+[x.mentions?'伤停提及 '+x.mentions+' 条':'',x.verified_missing?'核实缺阵 '+x.verified_missing+' 人':'缺阵人数待核',x.short_rest?'短休，逐项核查':''].filter(Boolean).join('，');
    }).join('；'):'';
    const exclusions=Array.isArray(a.excluded) && a.excluded.length?'<p>原文排除或否决：'+esc(a.excluded.join('、'))+'</p>':'';
    return '<section class="transition32"><b>'+esc(title)+'</b><p>'+esc(a.reason)+'</p>'+shape+
      (changed?'<p>失效条件：'+esc(a.invalidation)+'</p>':'')+
      (rows?'<details><summary>查看 '+items.length+' 条候选及让球结算</summary>'+exclusions+(a.baseline_paths?'<p>原判 '+esc(a.baseline)+' · 近 30 天同场地'+pathSummary(a.baseline_paths)+'</p>':'')+(cautions?'<p>'+esc(cautions)+'</p>':'')+rows+
      '<small>'+esc(books?'大 3 及受让方同公司核对：'+books:'缺少一致的大 3 与受让方报价支持。')+' 组合报价覆盖多个比分。</small></details>':'')+'</section>';
  }

  function renderLines(m) {
    const p=m.p, a=p.adaptive_lines, late=m.late;
    if (!a || a.version!=='v31' || m.abstain) return '';
    // v37 groups 5 and 6+ together. Use the same weights as the range panel above.
    const weights=p.analysis_policy==='score-first-v37'?p.goal_pressure?.goal_range?.weights:a.ranges;
    const ranges=Object.entries(weights||{}).filter(([,v])=>num(v)!==null).sort((x,y)=>y[1]-x[1]);
    const c=a.context||{}, decision=a.decision||{}, team=c.teams||{}, table=c.table||{};
    const headline=(label,value,note)=>'<section><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong><span>'+esc(note)+'</span></section>';
    const standings=side=>{
      const t=team[side]||{}, raw=t.verified_table?.rank?t.verified_table:table[side], v=t.venue_30||{}, f=c.reported_form?.[side];
      const record=Object.entries(v.scores_for_against||{}).slice(0,3).map(([s,n])=>s+' × '+n).join('、');
      return '<p><b>'+esc(side==='home'?m.home:m.away)+'</b>　'+esc([raw?.rank?'第 '+raw.rank+' 位 · '+raw.points+' 分':c.official_rank_note?.[side]?'体彩列第 '+c.official_rank_note[side]+' 位，积分待核':'名次待核',
        v.n?'同场地 '+v.n+' 场，零封 '+v.clean+' 场，未进球 '+v.blank+' 场':'同场地样本不足',record?'本队进球在前：'+record:'',
        f?'近 '+f.n+' 场 '+f.w+' 胜 '+f.d+' 平 '+f.l+' 负':'',t.next_hours?'下场距本场 '+t.next_hours+' 小时 · '+t.next_opponent:'',
        t.short_turnaround?'短休，需核对轮换':'',t.missing_players?.length?'缺阵：'+t.missing_players.join('、'):t.reported_absence_mentions?'伤停标记 '+t.reported_absence_mentions+' 条，待确认':'伤停待核'].filter(Boolean).join('；'))+'</p>';
    };
    const risk=m.risks.find(x=>x.label!=='副文比分'), roster=late?.late_lineup_diff;
    const xi=roster?.home?.start?.length===11 && roster?.away?.start?.length===11;
    const books=new Set((p.international_lines?.quotes||[]).map(q=>q.market));
    const multi=books.size>0 || p.titan_1x2?.quotes?.length>0 || Boolean(p.market_lens?.observed_book);
    const stars=xi && ['h2h','spreads','totals'].every(k=>books.has(k))?'★★★':multi?'★★☆':'★☆☆';
    const explain=v=>v?.confirmed?'≤ '+v.cut+' · 后段通过':v?'≤ '+v.cut+' · 待验证':'样本不足';
    const bands=['0','4','5','6','7+'].map(k=>{
      const b=a.bands?.[k]||{},h=b.history||{},w=h.within;
      return '<tr><th>'+esc(k)+' 球</th><td>'+esc(b.quote??'—')+'</td><td>'+esc(b.reference??'—')+'</td><td>'+esc(w?.n?w.exact+'/'+w.n:'—')+'</td><td>'+esc(explain(h.zone_cut))+'</td></tr>';
    }).join('');
    const ladder=a.goal_ladder, curve=a.goal_curve;
    const peakRows=ladder?.peaks?['0','1','2','3','4','5','6','7+'].map(k=>{
      const q=ladder.peaks[k], passed=q?.status==='supported';
      const price=p.market_quotes?.total_goals?.[k];
      const note=passed?(ladder.peak_hits?.includes(k)?'本场落入':'本场在区间外'):q?'待验证':'样本不足';
      return '<tr>'+[k,price??'—',q?'('+q.over+', '+q.cut+']':'—',q?.test?.n?q.test.same+'/'+q.test.n:'—',note].map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>';
    }).join(''):'';
    const steps=Array.isArray(ladder?.crossings)?ladder.crossings.map(x=>x.from+'→'+x.to).join('、'):'';
    const goalNote=num(curve?.centre)!==null?'<p><b>总进球报价曲线</b> · 重心 '+curve.centre.toFixed(2)+'，最低赔 '+esc(curve.mode===7?'7+':curve.mode)+' 球。'+esc(steps?'满足衔接条件：'+steps:'暂无通过检验的相邻档衔接。')+'</p>':'';
    const peakTable=peakRows?'<div class="lines-table"><table><thead><tr><th>档位</th><th>本场</th><th>峰值候选区间</th><th>后段命中</th><th>状态</th></tr></thead><tbody>'+peakRows+'</tbody></table></div>':'';
    const shift=late?.goal_shift;
    const movement=Array.isArray(shift?.centre) && Array.isArray(shift?.four_plus) && shift.four_plus.every(Number.isFinite)
      ? '<p>早盘 → 临场 · 报价重心 '+esc(shift.centre.join(' → '))+'，4+ 报价权重 '+esc(shift.four_plus.map(v=>(100*v).toFixed(1)+'%').join(' → '))+'。原主线按赛前记录结算。</p>':'';
    const lateDetails=late?'<div class="late-note"><b>开球前 '+esc(late.minutes)+' 分钟复核</b> · '+esc(dateTime(awareTime(late.checked_at)))+'<p>'+esc(['home','away'].map(s=>{
      const t=roster?.[s];return (s==='home'?'主队':'客队')+'：'+(Array.isArray(t?.start)?t.start.join('、'):'首发未确认')+(Array.isArray(t?.entered)?'；新增 '+t.entered.length+' 人':'');
    }).join('　'))+'</p>'+(xi && late.lineup_source?'<p>首发来源 · '+sourceLink(late.lineup_source)+'</p>':'')+
      observedBook(late.observed_book,'临场公司报价')+movement+detail('相比早盘的报价变化',late.price_changes)+detail('主队让球变化',late.line_changes)+'</div>':'';
    const ranked=(p.top3||[]).map(x=>canonicalScore(x.score)).filter(Boolean).join(' / ');
    return '<div class="lines31"><div class="grid31">'+headline(p.score_display===false?'方向参考':'主线与次选',p.score_display===false?mainSignal(p).value:ranked||'—',a.market_type==='handicap_only'?'让球与总球联合推算':'按赛前证据排序')+
      headline('进球区间 · 报价占比',ranges.slice(0,2).map(([k,v])=>k+' 球 '+(100*v).toFixed(1)+'%').join(' · ')||'报价不全',ranges.length?'完整八档去水，非赛果保证':'来源或八档总球报价不完整')+
      headline('风险情景',risk?.score||'未列出',risk?.reason||'证据不足')+headline('资料完整度',stars,(multi?'跨源赔率':'单源赔率')+' · '+(xi?'临场首发已核实':c.confirmed_lineup?'早盘首发已核实':'首发待核'))+'</div>'+
      renderTransition(p)+renderSources(p,table)+
      (decision.reason && decision.action!=='compare_only' && p.score_scenarios?.transition_review?.action!=='promote'?'<p class="line-reason">'+esc(({third:'第三候选调整',promote:'主线调整',keep:'报价核对'})[decision.action])+' · '+esc(decision.reason)+'</p>':'')+
      '<details><summary>查看五档锚点、积分和轮换依据'+(late?' · 已更新临场':'')+'</summary><div class="lines-body">'+standings('home')+standings('away')+
      (table.rank_conflict?'<p>通用排名与当前赛事不同，按本赛事核对。</p>':'')+
      '<p>滚动 90 天 · 同源 '+esc(a.n)+' 场，同赛事 '+esc(a.league_n)+' 场。参考价内统计精确档；区间看零球档的 0–2 球，其余看至少该球数。</p>'+
      '<div class="lines-table"><table><thead><tr><th>总球</th><th>本场</th><th>参考价</th><th>价内命中</th><th>区间切点</th></tr></thead><tbody>'+bands+'</tbody></table></div>'+
      goalNote+peakTable+lateDetails+detail('让平、零封及高球的跨玩法对照',a.paths)+detail('国际公司 · 欧赔与让球、大小球',p.international_lines)+detail('时间分组与同联赛样本',a.bands)+'</div></details></div>';
  }

  function renderMatch(m) {
    const p = m.p, r = m.raw;
    const scorePolicy = String(p.analysis_policy || '').startsWith('score-first-');
    const probs = scorePolicy ? null : probabilities(p);
    const candidates = p.top3 || p.top_score_candidates || p.top_scores || [];
    const reason = p.reason || p.ai_native_reason || p.final_ai_analysis || p.contextual_logic || '本轮未提供主线文字分析';
    const blocks = [
      ['v27 比分选择',p.score_selector_v2_used ? {主比分:p.predicted_score,GPT终审原比分:p.final_referee_score,场景:p.score_selection_context?.match_type} : null],
      ['球队 DNA 档案',p.team_dna_analysis ? null : p.elite_frontend?.team_dna_comparison],['赔率风险',p.elite_frontend?.bookmaker_insight],
      ['比分分布',p.elite_frontend?.score_heatmap?.heatmap?.flat().filter(c=>c.label).map(c=>c.score+' · '+c.label)],
      ['风险评估',p.team_dna_analysis && p.elite_frontend?.risk_radar ? {risk_level:p.elite_frontend.risk_radar.risk_level,bookmaker_risk:p.elite_frontend.risk_radar.bookmaker_risk} : p.elite_frontend?.risk_radar],['候选比分及理由',candidates],['盘口尾部观察（赔率推导，并非 AI 推荐）',p.all_tail_scores],['锚点审计',p.anchor_audit],['公司交叉审计',p.bookmaker_cross_audit],
      ['盘口解读',p.market_interpretation],['盘口与市场来源',scorePolicy ? null : r.global_odds || r.international_odds || r.odds_movement],
      ['球探公司胜平负观测',p.titan_1x2],['报价成本核验',p.market_margin_audit],['盘口风险假设与反证',p.market_risk_audit],
      ['五玩法原始报价',p.market_quotes || {result:p.result_odds}],['报价来源与截止时间',{...(p.market_source || {}),analysis_cutoff:p.analysis_cutoff}],['近期赛况',p.recent_form || r.recent_form],['跨赛事下场赛程',p.next_schedule],['比分及跨玩法报价',p.linked_markets || m.settled?.linked_markets],
      ['伤停与首发来源',p.fixture_details || r.fixture_details],['报价时间线',p.quote_timeline || r.quote_timeline],
      ['历史相似与反向案例',p.historical_cases || r.historical_cases],
      ['截至 5 月 1 日的线上版本对照',p.published_history ? {
          历史范围:p.published_history.cutoff,相近报价记录:p.published_history.comparable_count ?? 0,
          历史报价规则:(p.published_history.observations || []).map(x=>x.rule+' · '+x.market+' @ '+x.odds),
          当时发布的预测:(p.published_history.cases || []).map(x=>x.day+' '+x.home+' vs '+x.away+' · '+x.published_score)
        } : null],
      ['历史覆盖与缺口',p.history_coverage || r.history_coverage],['采集诊断',p.collection_diagnostics || r.collection_diagnostics],
      ['资金流分析（仅按来源陈述）',p.money_flow],['战术与节奏',p.tempo_xg_tactical_audit],['赛前因素',p.pre_match_factor_audit],
      ['比分排除与相邻比分比较',p.score_elimination_audit || p.score_cluster_audit],['反向风险',p.upset_evidence],
      ['外部事实与来源',p.external_fact_table],['来源冲突',p.source_conflict_audit],['证据缺口',p.minimum_evidence_needed],
      ['质量检查',p.data_quality],['原始副文',p.contextual_logic],['校验提示',p.validation_warnings],
      ['推荐闸门',p.recommend_gate_reasons || p.recommendation_downgrade_reasons],['原始玩法分析',p.bet_recommendation]
    ].map(([k,v]) => detail(k,v)).join('');
    const states = {fresh:'赛前记录',stale:'历史记录',unknown:'时间待核验'};
    const scoreChips = items => items.map(x=>`<span class="score-chip" title="${esc(x.label+' · '+x.reason)}">${esc(x.score)}</span>`).join('');
    const risk = m.risks.filter(x=>x.label !== '副文比分' && x.score !== canonicalScore(p.predicted_score));
    const prose = m.risks.filter(x=>x.label === '副文比分');
    const secondary = (Array.isArray(p.top3) ? p.top3.slice(0,3) : []).map(c => ({
      score:canonicalScore(typeof c === 'string' ? c : c?.score), logic:c?.logic
    })).filter((c,i,all) => c.score && c.score !== canonicalScore(p.predicted_score) && all.findIndex(x => x.score === c.score) === i);
    const zeroRoles = [canonicalScore(p.predicted_score) === '0-0' && '主线', canonicalScore(p.score_scenarios?.challenger?.score) === '0-0' && '正式备选',
      secondary.some(c=>c.score === '0-0') && '前三次选', risk.some(c=>c.score === '0-0') && '风险比分'].filter(Boolean);
    const reasonText = typeof reason === 'string' ? reason : Object.values(reason).filter(v=>typeof v==='string').join('；');
    const timeLabel = Number.isFinite(m.kickoff) ? dateTime(m.kickoff) : /^\d{4}-\d\d-\d\d$/.test(r.date || '') ? r.date+' · 时间待核验' : '时间待核验';
    const direction = {home:'主胜',draw:'平局',away:'客胜'}[p.final_direction] || '';
    const signal = mainSignal(p);
    const riskDetails = m.risks.map(x=>`<div class="risk-explanation"><strong>${esc(x.score)}</strong><div><span class="badge">${esc(x.label)}</span><p>${esc(x.reason)}</p></div></div>`).join('') || '<p class="muted">未提供风险比分</p>';
    return `<article class="match-card" id="${m.key}">
      <header class="match-head"><div class="match-meta"><span class="league-name">${esc(m.league)}</span><span>${esc(r.match_num || r.match_id || r.id || '')}</span><time>${esc(timeLabel)}</time></div><div class="match-badges"><span class="badge tier-${esc(m.tier)}">评级 ${esc(m.tier === 'unknown' ? '未知' : m.tier)}${m.tier === 'D' ? ' · 仅分析' : ''}</span><span class="record-state">${states[m.state]}</span></div></header>
      <div class="match-summary">
        <div class="team-name home-team">${esc(m.home)}<small>主队</small></div>
        <section class="primary-score"><span class="column-label">${m.state === 'stale' ? '原' : ''}${esc(signal.label)}</span><div class="score-row"><strong class="score ${m.abstain ? 'missing' : p.score_display===false ? 'signal-value' : ''}">${esc(m.abstain ? '未给出' : signal.value)}</strong>${p.score_display===false && !m.abstain?'':'<span class="direction">'+esc(m.abstain?'弃权':direction)+'</span>'}</div></section>
        <div class="team-name away-team">${esc(m.away)}<small>客队</small></div>
      </div>
      ${renderContest(p,secondary,risk)}
      ${renderPaths(p)}
      ${renderGate(p)}
      ${renderSettlement(m.settled,m)}
      ${renderLines(m)}
      ${p.score_display===false?'':renderDecision(m)}
      <div class="scenario-strip">
        <section class="risk-summary"><span class="column-label">风险比分 <small>独立于评级</small></span><div class="score-chips">${scoreChips(risk) || '<span class="muted">未提供</span>'}</div></section>
        <section class="prose-summary"><span class="column-label">副文提及 <small>不等于推荐</small></span><div class="score-chips">${scoreChips(prose) || '<span class="muted">无额外比分</span>'}</div></section>
      </div>
      ${secondary.length ? '<p class="pipeline-note">前三候选中的次选 · ' + secondary.map(c => esc(c.score) + (c.logic ? '（' + esc(c.logic) + '）' : '')).join('、') + '</p>' : ''}
      ${scorePolicy ? '<p class="pipeline-note"><strong>0-0 核对 · ' + esc(zeroRoles.join('、') || '未入选') + '</strong> · ' + (p.score_scenarios?.price_balance || p.score_scenarios?.transition_review?.action==='promote' ? 'GPT 原判说明：' : '') + esc(p.anchor_audit?.zero_zero || '缺少赛前说明') + '</p>' : ''}
      <div class="reason-preview"><span>${p.score_refine_audit || p.score_selector_v2_used ? 'GPT 终审依据' : '核心判断'}</span><p>${esc(statusText(reasonText))}</p></div>
      <details class="analysis-fold"><summary>查看比分取舍、五步分析与模型记录</summary>
      ${p.score_display===false?renderDecision(m):''}
      ${renderScenarios(p)}
      ${renderRefereeChecks(p)}
      ${renderCandidateMarkets(p)}
      ${renderGoalAnchors(p,m.settled)}
      ${renderPriceBalance(p)}
      ${renderLeagueReview(p)}
      ${renderMarketWatch(p,m.settled)}
      ${renderDNA(p)}
      ${renderBookmakerPanel(p)}
      ${renderJointMatrix(p)}
      <div class="match-bottom"><span class="probabilities">${scorePolicy ? '比分情景分析 · 不作概率定价' : probs ? probs.map((v,i)=>`${['主','平','客'][i]} ${v}%`).join('　') : '胜平负概率未提供'}</span><span class="availability">${m.eligible ? '赛前可关注' : m.state === 'stale' ? '保留原判断 · 不作当前推荐' : '仅供分析'}</span></div>
      <div class="match-analysis">
        ${renderReading(p)}
        <div class="analysis-heading"><h3>${p.role_reports && Object.keys(p.role_reports).length ? 'GPT 多视角分析' : '历史模型分析对照'}</h3><span>独立初审 → 唯一终审</span></div>
        ${renderModels(p)}
        <div class="reading-columns"><section class="evidence-section"><h3>风险 D / 副文比分 · 情景依据</h3>${riskDetails}</section>${detail('判决可能失效的条件与证据缺口',{why_this_can_fail:p.recommendation?.why_this_can_fail || [],missing:p.recommendation?.minimum_evidence_needed || p.data_quality?.missing || []})}</div>
      </div>
      </details>
      <details class="analysis-details"><summary>盘口与来源明细 <span>候选审查 · 报价成本 · 原始记录 <i aria-hidden="true">＋</i></span></summary><div class="detail-content">
        ${detail('总进球 / 双方进球',[p.goal_band,p.btts,p.goal_range].filter(present).join(' / '))}
        <div class="evidence-grid">${blocks}</div>
        <section class="evidence-section league-section"><h3>联赛与赛程证据</h3>${renderLeagueContext(p.league_context || r.league_context)}</section>
        <details class="technical-details"><summary>数据来源与模型记录</summary><div class="technical-content">${scorePolicy ? '' : detail('原始胜平负报价',{home:r.sp_home ?? null,draw:r.sp_draw ?? null,away:r.sp_away ?? null})}<details><summary>查看原始数据</summary><pre>${esc(JSON.stringify(r,null,2))}</pre></details></div></details>
      </div></details>
    </article>`;
  }
  const structuredRiskCount = m => m.risks.filter(x=>x.label !== '副文比分').length;
  function filterMatches(rows, f) {
    const out = rows.filter(m => (!f.league || m.league === f.league) && (!f.tier || m.tier === f.tier) && (!f.search || [m.home,m.away,m.league,m.raw.match_num,m.raw.id].join(' ').toLowerCase().includes(f.search.toLowerCase())) && (!f.status || (f.status === 'risk' ? structuredRiskCount(m) > 0 : ['today','eligible','abstain'].includes(f.status) ? m[f.status] : m.state === f.status)));
    if (f.sort === 'kickoff') out.sort((a,b) => (a.kickoff || Infinity)-(b.kickoff || Infinity));
    if (f.sort === 'tier') out.sort((a,b) => 'SABCD'.indexOf(a.tier) - 'SABCD'.indexOf(b.tier));
    if (f.sort === 'risk') out.sort((a,b) => structuredRiskCount(b) - structuredRiskCount(a));
    return out;
  }
  function renderLockedResults(review) {
    if (!review?.games?.length) return '';
    const items = review.games.map(g => {
      const prices = g.linked_markets?.previous_league_quotes?.bands;
      return `<li><strong>${esc(g.home_team)} · ${esc(g.away_team)}</strong> · 终场 ${esc(g.actual_score)}
        · 首次主线 ${esc(g.primary)} · 备选 ${esc(g.challenger || '缺失')}
        · 7+ 报价 ${esc(prices?.['7+']?.odds ?? '未知')} · 零球报价 ${esc(prices?.['0']?.odds ?? '未知')}
        · ${sourceLink(g.source_url)}</li>`;
    }).join('');
    return `<details class="evidence-section"><summary>已核验赛果 · ${esc(review.games.length)} 场</summary><ul>${items}</ul></details>`;
  }
  function renderPriceReview(review) {
    const groups = review?.price_groups_review;
    if (!groups) return '';
    const aggregate = (band, keys)=>{
      const counts = {n:0,exact:0,small:0,four_plus:0,five_plus:0,five_six:0};
      for (const key of keys) {
        const g = groups[band]?.[key];
        if (!g?.n) continue;
        for (const field of Object.keys(counts)) counts[field] += g[field];
      }
      return counts;
    };
    const rows = [['0',11,'small','≤2 球'],['4',5.25,'four_plus','≥4 球'],['5',10,'five_plus','≥5 球'],
                  ['6',13,'five_six','5–6 球'],['7+',23,'five_six','5–6 球']].map(([band,limit,field,label])=>{
      const on = aggregate(band,band==='7+'?['lt13','13to23']:band==='6'?['on']:['below','near','above']);
      const off = aggregate(band,[band==='7+'?'ge23':'off']);
      if (!on.n && !off.n) return '';
      const rate = (counts,k)=>counts.n && Number.isInteger(counts[k]) && Number.isInteger(counts.n) ? counts[k]+'/'+counts.n : '无样本';
      const compare = k=>rate(on,k)+' 对 '+rate(off,k);
      return '<li><b>'+band+' 球低于 '+limit+'</b> · '+label+' '+compare(field)+'；'+(band==='7+'?'至少 7 球':band==='0'?'0-0':'恰好 '+band+' 球')+' '+compare('exact')+'</li>';
    }).join('');
    return rows ? '<details class="review-fold"><summary>总进球报价复盘 · 五档对照</summary><p class="pipeline-note">全部联赛首次锁档，低于阈值组 对 不低于阈值组。分母为该组有完整赛前报价和赛果的场次，同场可能触发多档。</p><ul>'+rows+'</ul></details>' : '';
  }
  function renderRun(d, rows) {
    const run = d.runtime?.ai_run || {};
    const enrich=d.runtime?.schedule?.enrich;
    const coverage=enrich?.total?'<p class="pipeline-note">'+esc((enrich.warning?'数据缺口 · ':'')+'API-Football 赛事匹配 '+enrich.fixture_matched+'/'+enrich.total+'，双方赛季统计未补齐 '+enrich.failed+' 场。')+'</p>':'';
    const check = d.runtime?.schedule?.sporttery;
    const gaps = Array.isArray(check?.unresolved) ? check.unresolved : Array.isArray(check?.missing) ? check.missing : [];
    const schedule = check ? '<p class="pipeline-note">'+esc(check.status==='checked'?'体彩在售赛程核对：同场 '+check.matched+' 场，补齐 '+(check.added?.length||0)+' 场，身份待核 '+(check.conflicts?.length||0)+' 场。'+(gaps.length?'缺失场次：'+gaps.map(r=>r.match_num+' '+r.home_team+' vs '+r.away_team).join('；'):''):'体彩在售赛程未能核对。')+'</p>' : '';
    const counts = d.runtime?.score_distribution;
    const alerts = Array.isArray(counts?.warnings) ? counts.warnings : [];
    const concentration = counts ? '<div class="transition32"><b>本轮比分自检 · '+esc(counts.reviewed)+' / '+esc(counts.n)+' 场完成比较</b><p>'+esc('2-1 或 2-0：'+counts.common+' 场，四球以上：'+counts.four_plus+' 场，跨玩法调整：'+counts.changed+' 场，同向次选调整：'+(counts.mitigated??0)+' 场，暂停精选：'+counts.held+' 场。')+'</p>'+(alerts.length?'<p>集中提醒：'+esc(alerts.join('；'))+'。详见逐场核验记录。</p>':'')+'</div>':'';
    const total = run.total_matches ?? rows.length;
    const good = run.successful_matches ?? rows.filter(m=>!m.abstain).length;
    const panel = run.run_mode === 'panel';
    const gptRoles = run.provider === 'gpt' && Array.isArray(run.roles);
    const review = d.runtime?.scenario_review;
    const decisions = review?.secondary_comparison?.locked_decisions;
    const latest=review?.v37_first_locks;
    const pathLocks=latest?.settled?'<p class="pipeline-note">'+esc('v37 真实首锁 · '+latest.settled+' 场，主选 '+latest.primary+'，前三 '+latest.top3+'，仅风险 '+latest.risk_only+'。净胜差 '+latest.margin+'，双方进球判断 '+latest.btts+'，让球 '+latest.handicap+'/'+latest.handicap_n+'。区间对照 '+latest.range_hits+'/'+latest.range_n+'，按主选推区间 '+latest.baseline_hits+'/'+latest.range_n+'。4+ 提醒命中 '+latest.screen_hits+'，误报 '+latest.screen_false+'；实际 7+ 超出候选 '+latest.above_seven+'/'+latest.seven+'。换对 '+latest.gained+'，换错 '+latest.lost+'。')+'</p>':'';
    const live=review?.v36_first_locks;
    const newLocks=live?.settled?'<p class="pipeline-note">'+esc('v36 真实首锁 · 已结算 '+live.settled+' 场，主选 '+live.primary+'，方向 '+live.direction+'，前三覆盖 '+live.top3+'，仅风险 '+live.risk_only+'。有次选的 '+live.paired+' 场中主选中 '+live.first_paired+'，第二比分中 '+live.second+'。改分 '+live.changed+'，换对 '+live.gained+'，换错 '+live.lost+'，4+ 识别 '+live.detected+'/'+live.high+'。')+'</p>':'';
    const draw = review?.matrix_to_draw;
    const drawChanges = draw ? '<p class="pipeline-note">矩阵把胜负改为平局 ' + esc(draw.n) +
      ' 场：方向救回 ' + esc(draw.direction_gained) + '、损失 ' + esc(draw.direction_lost) +
      '、两边都错 ' + esc(draw.direction_neither) + '；精确比分救回 ' + esc(draw.exact_gained) + '、损失 ' + esc(draw.exact_lost) + '。</p>' : '';
    const changes = decisions ? `<p class="pipeline-note">副选升主线 · 旧版两条规则赛前锁档已结算 ${esc(decisions.samples)} 场 · 实际替换 ${esc(decisions.promoted)} 场 · 换对 ${esc(decisions.gained)} · 换错 ${esc(decisions.lost)}</p>` : '';
    const channel = (key, label) => {
      const counts = review?.channels?.[key];
      return counts ? label + ' ' + esc(counts.hits) + '/' + esc(counts.samples) : '';
    };
    const channels = [channel('structured_risk','结构化风险覆盖'), channel('ranked_alternatives','前三次选覆盖'), channel('reviewed_challenger','终审提出的备选'),
      channel('matrix_only_challenger','仅矩阵选出的备选')].filter(Boolean).join(' · ');
    const ranks = review?.rank_comparison;
    const rankReport = [['second','第二候选'],['third','第三候选'],['one_less_same','少一球且同向'],['one_less_shift','少一球且改向']].map(([key,name])=>{
      const c = ranks?.[key];
      return c?.samples ? '<p class="pipeline-note">'+name+' · '+esc(c.samples)+' 场，主线中 '+esc(c.primary_hits)+' 场，次选中 '+esc(c.alternative_hits)+' 场，方向改对 '+esc(c.direction_gained)+' 场、改错 '+esc(c.direction_lost)+' 场。</p>' : '';
    }).join('');
    const reviewText = review ? `<p class="pipeline-note">赛前锁档复盘 · 主线、GPT 原判与备选同组已结算 ${esc(review.samples)} 场 · 主线命中 ${esc(review.hits?.primary)} · GPT 原判 ${esc(review.hits?.gpt)} · 备选 ${esc(review.hits?.challenger)} · 待赛果 ${esc(review.pending)} · 缺完整配对 ${esc(review.unpaired)}${channels ? '<br>' + channels : ''}</p>` : '';
    const state = !total ? '等待数据' : good === total ? '分析完成' : good ? '部分完成' : '暂无有效终审';
    const failed = (run.batches || []).filter(b=>!b.ok).length;
    return renderRound(rows) + `<div class="run-heading"><div><span class="eyebrow">ANALYSIS PIPELINE</span><h2>${state} <strong>${esc(good)} / ${esc(total)}</strong></h2></div><p>${esc(run.request_count ?? '—')} 次请求 · ${esc(run.cache_hits ?? 0)} 次缓存${failed ? ` · ${failed} 次请求失败` : ''}</p></div>
      ${gptRoles ? renderModelStamp(run,rows) : ''}
      ${pathLocks}${newLocks}${schedule}${coverage}${concentration}${renderPriceReview(review)}
      <div class="pipeline">${gptRoles ? '<span><b>01</b> GPT · 盘口与历史</span><span><b>02</b> GPT · 近况与风险</span><span class="referee"><b>03</b> GPT · 终审</span>' : panel ? '<span><b>01</b> GPT · 盘口主线</span><span><b>02</b> Grok · 独立反证</span><span class="referee"><b>03</b> Gemini · 终审裁决</span>' : '<span><b>01</b> 赛前证据</span><span><b>02</b> '+esc(run.primary_model?.toUpperCase() || '历史模型')+' · 分析</span><span><b>03</b> 协议与时间核验</span>'}</div>
      <p class="pipeline-note">${gptRoles ? '同一 GPT 的两组初审并行，再由 GPT 终审；观点一致不等于独立证据。' : '历史快照按生成时的模型流程展示。'} ${good < total ? '缺失结果保留失败状态，已有初审可在完整分析中查看。' : '主线、风险与评级分别呈现。'}</p>${review ? `<details class="review-fold"><summary>历史首锁复盘 · ${esc(review.settled ?? review.samples ?? 0)} 场已结算</summary><p class="pipeline-note">${[channel('primary','主比分'),channel('gpt','GPT 原判'),channel('direction','胜平负')].filter(Boolean).join(' · ')}。风险栏可能包含多个比分，覆盖数不能当作单选命中数。</p>${reviewText}${rankReport}${drawChanges}${changes}${renderLockedResults(review)}</details>` : ''}`;
  }
  async function start() {
    const $ = id => document.getElementById(id);
    let rows = [], data = {}, refreshTimer;
    function render() {
      // Keep nested disclosures open across time checks and filter changes.
      const states = new Map([...document.querySelectorAll('#matches article, #run-status')].map(el=>
        [el.id, [...el.querySelectorAll('details')].map(d=>d.open)]));
      rows = getMatches(data).map((m,i) => normalizeMatch(m,data,Date.now(),i));
      const filtered = filterMatches(rows,Object.fromEntries(['search','league','tier','status','sort'].map(k => [k,$(k).value])));
      $('matches').innerHTML = filtered.map(renderMatch).join('') || '<div class="empty">当前条件下没有比赛。可重置筛选查看全部快照。</div>';
      $('result-count').textContent = `${filtered.length} / ${rows.length} 场`;
      document.querySelectorAll('#matches .analysis-details, #matches .analysis-fold').forEach(d => d.open = $('expand-all').checked);
      const metrics = [['比赛记录',rows.length],['有效主线',rows.filter(m=>!m.abstain).length],['当前可关注',rows.filter(m=>m.eligible).length],['风险情景',rows.filter(m=>structuredRiskCount(m)).length],['D 级观察',rows.filter(m=>m.tier==='D').length],['缺失终审',rows.filter(m=>m.abstain).length]];
      $('run-status').innerHTML = renderRun(data, rows);
      document.querySelectorAll('#matches article, #run-status').forEach(el=>{
        const saved = states.get(el.id);
        if (saved) el.querySelectorAll('details').forEach((d,i)=>{ if (i < saved.length) d.open=saved[i]; });
      });
      const counts = {all:rows.length,d:rows.filter(m=>m.tier==='D').length,risk:rows.filter(m=>structuredRiskCount(m)).length,today:rows.filter(m=>m.today).length};
      document.querySelectorAll('[data-count]').forEach(e=>e.textContent=counts[e.dataset.count]);
      document.querySelectorAll('[data-view]').forEach(e=>e.setAttribute('aria-pressed',String(e.dataset.view === ($('tier').value==='D' ? 'd' : ['risk','today'].includes($('status').value) ? $('status').value : !$('tier').value && !$('status').value ? 'all' : ''))));
      $('metrics').innerHTML = metrics.map(([k,v])=>`<div class="metric"><strong>${v}</strong><span>${k}</span></div>`).join('');
      const stamp = snapshotTime(data), stale = !Number.isFinite(stamp) || Date.now()-stamp>86400000 || stamp>Date.now()+300000;
      $('snapshot-status').className = 'snapshot-banner'+(stale?' stale':'');
      $('snapshot-status').innerHTML = `<strong>${stale ? '历史快照' : '赛前快照'}</strong><p>${esc(dateTime(stamp))} 更新${stale ? ' · 仅回看原判断，暂无当前推荐' : ' · 北京时间'}</p>`;
      $('version').textContent = '页面 v37 · 数据：'+(data.version || data.engine_version || data.runtime?.ai_run?.engine_version || '历史版本');
      $('watchlist').hidden = false;
      $('watchlist').innerHTML = renderWatchlist(filtered);
    }
    async function load() {
      $('refresh').disabled = true;
      try {
        const response = await fetch('data/predictions.json?t='+Date.now(),{cache:'no-store'});
        if (!response.ok) throw Error('HTTP '+response.status);
        const next = await response.json();
        if (snapshotTime(next) !== snapshotTime(data)) {
          $('matches').replaceChildren();
          $('run-status').replaceChildren();
        }
        data = next;
        // The separately published settlement may postdate this immutable prediction.
        try {
          const reviewResponse = await fetch('data/forward_review.json', {cache:'no-store'});
          if (reviewResponse.ok) {
            const review = await reviewResponse.json();
            const current = awareTime(data.runtime?.scenario_review?.as_of);
            const stamp = awareTime(review.as_of);
            if (review.scope === 'strict_forward' && Array.isArray(review.games) && stamp <= Date.now() &&
                (!Number.isFinite(current) || stamp > current)) {
              data.runtime = {...data.runtime, scenario_review:review};
            }
          }
        } catch { /* The saved prediction still carries its original review. */ }
        if (/^MAX-v3[1234567](?:-|$)/.test(next.version||'')) {
          try {
            const response=await fetch('data/late_review.json',{cache:'no-store'});
            if (response.ok) {
              const aux=await response.json();
              if (aux.snapshot && aux.snapshot===next.published_at) data.lateMatches=Object.values(aux.games||{});
            }
          } catch { /* Late evidence is optional. */ }
        }
        const selected = $('league').value;
        $('league').innerHTML = '<option value="">全部联赛</option>'+[...new Set(getMatches(data).map(m=>m.league || '未知联赛'))].sort().map(l=>`<option value="${esc(l)}">${esc(l)}</option>`).join('');
        $('league').value = selected;
        render();
        clearInterval(refreshTimer); refreshTimer = setInterval(render,60000);
      } catch(e) {
        $('snapshot-status').className = 'snapshot-banner error';
        $('snapshot-status').innerHTML = `<strong>快照载入失败</strong><p>${esc(e.message)}，请点击刷新重试。</p>`;
        $('watchlist').innerHTML = '';
        $('matches').innerHTML = '<div class="empty">当前数据不可用，推荐已关闭。</div>';
        clearInterval(refreshTimer);
      } finally { $('refresh').disabled = false; }
    }
    for (const k of ['search','league','tier','status','sort']) $(k).addEventListener(k==='search'?'input':'change',render);
    $('expand-all').addEventListener('change',()=>document.querySelectorAll('#matches .analysis-details, #matches .analysis-fold').forEach(d=>d.open=$('expand-all').checked));
    document.querySelectorAll('[data-view]').forEach(button=>button.addEventListener('click',()=>{
      const view=button.dataset.view; $('tier').value=view==='d' ? 'D' : '';
      $('status').value=['risk','today'].includes(view) ? view : ''; render();
    }));
    $('reset').addEventListener('click',()=>{for(const k of ['search','league','tier','status']) $(k).value='';$('sort').value='source';render();});
    $('refresh').addEventListener('click',load);
    $('run-status').addEventListener('click',event=>{
      const link = event.target.closest('.round-row');
      if (link && !$(link.hash.slice(1))) $('reset').click();
    });
    await load();
  }
  return {getMatches,probabilities,normalizeMatch,renderRound,models,renderModels,renderLeagueContext,renderBookmakerPanel,renderJointMatrix,renderMatch,renderWatchlist,filterMatches,renderRun,start};
})();
if (typeof document !== 'undefined') Dashboard.start();
