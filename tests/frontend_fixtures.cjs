'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const context = vm.createContext({ console, Date, Intl, URL });
vm.runInContext(fs.readFileSync(path.join(root, 'assets/dashboard.js'), 'utf8'), context);
const ui = context.Dashboard;
const now = Date.parse('2026-09-19T08:00:00Z');
const snapshot = { update_time: '2026-09-19 15:30:00', scope: 'today_only' };
const match = { id: 1, league: '英超', home_team: '主队', away_team: '客队', date: '2026-09-19', kickoff_at: '2026-09-19T12:00:00Z', prediction: { predicted_score: '2-1', final_direction: 'home', recommendation_tier: 'D', recommend_gate_pass: false, risk_score_candidates: [{ score: '1-2', reason: '反击', risk_type: '风险D' }], reason: '副文保留2-2风险' } };
const clone = (v) => JSON.parse(JSON.stringify(v));
const view = (m = match, d = snapshot, at = now) => ui.normalizeMatch(m, d, at, 0);

test('five price bands distinguish original rankings, observed alternatives and promoted scores safely', () => {
  const m = clone(match), p = m.prediction;
  assert.doesNotMatch(ui.renderMatch(view(m)),/五档报价/);
  p.market_quotes = {total_goals:{'0':9,'4':5.25,'5':10,'6':13,'7+':23}};
  const archive = ui.renderMatch(view(m));
  assert.match(archive,/五档报价 · 按原报价回看/);
  assert.match(archive,/5 球 10 ≥ 10/);
  assert.doesNotMatch(archive,/替换末位/);
  p.linked_markets = {price_profile:{flags:{'0':true},zones:{'0':'near','4':'off','5':'off'},tail:'ge23',windows:{'0':[8.5,9.5]}},
    previous_league_quotes:{price_groups_review:{'0':{near:{n:12,exact:2}},'7+':{ge23:{n:20,five_six:4,seven_plus:1}}}}};
  const audit = {candidate:{score:'0-0',reason:'<svg onload=alert(1)>',quoted_odds:9},baseline:'2-1',
    before:['2-1','1-1','1-0'],after:['2-1','1-1','0-0'],history:{samples:34,gained:3,lost:4}};
  p.score_scenarios = {primary:'2-1',price_balance:audit};
  const html = ui.renderMatch(view(m));
  assert.match(html,/0-0 替换末位 1-0/);
  assert.match(html,/同联赛同价段恰好 0 球 2\/12/);
  assert.match(html,/5 或 6 球 4\/20，至少 7 球 1\/20/);
  assert.match(html,/可救回 3 场、丢掉 4 场/);
  assert.doesNotMatch(html,/<svg onload/);
  audit.candidate.score = '3-2';
  assert.match(ui.renderMatch(view(m)),/3-2 仅作赛前对照，未列入前三/);
  audit.promoted = true;
  assert.match(ui.renderMatch(view(m)),/3-2 已升主线/);
  audit.candidate = null;
  p.linked_markets.price_profile.flags['5'] = true;
  assert.match(ui.renderMatch(view(m)),/低球与高球信号冲突/);
  p.is_abstain = true;
  assert.doesNotMatch(ui.renderMatch(view(m)),/五档报价与比分取舍/);
});

test('league evidence keeps the correct denominators for favorites and goal ranges', () => {
  const m = clone(match);
  const profile = {league:'英超',local:{n:5,favorites:3,lost:0,held:1},peers:{n:7,favorites:0}};
  m.prediction.linked_markets = {previous_league_quotes:{league_review:profile,as_of:'2026-09-19T07:00:00Z'}};
  const html = ui.renderMatch(view(m));
  assert.match(html,/热门输球<\/strong> · 本联赛 0\/3 · 其余四联赛 无样本/);
  assert.match(html,/热门被逼平<\/strong> · 本联赛 1\/3/);
  profile.league='德甲'; profile.local.three_plus=4; profile.peers.three_plus=3;
  profile.same_combination={n:2,three_plus:1};
  assert.match(ui.renderMatch(view(m)),/≥3 球<\/strong> · 本联赛 4\/5 · 其余四联赛 3\/7 · 本联赛同组合 1\/2/);
  profile.league='荷甲'; profile.peer_leagues=['英超','德甲','意甲','西甲','法甲'];
  profile.local.four=1; profile.local.five_plus=3; profile.peers.five_plus=2;
  assert.match(ui.renderMatch(view(m)),/超过 4 球<\/strong> · 本联赛 3\/5 · 五大联赛 2\/7/);
});

test('four anchors keep strict boundaries, replay labels, missing prices and denominators distinct', () => {
  const m = clone(match), p = m.prediction;
  const limits = {'0':11,'4':5.25,'6':13,'7+':23};
  p.market_quotes = {total_goals:limits};
  const original = ui.renderMatch(view(m));
  assert.match(original,/四锚点 · 均未触发/);
  assert.match(original,/按原报价回看/);
  const prices = {'0':15,'4':5,'6':12,'7+':17};
  p.linked_markets = {watch_bands:[],goal_anchors:{prices,limits},previous_league_quotes:{anchor_review:{
    bands:{'4':{on:{n:3,exact:1,range:2},off:{n:0}}},combinations:{'4/6/7+':{n:3,under_2_5:0,four_plus:2,six_plus:1,seven_plus:0}}
  }}};
  const html = ui.renderMatch(view(m));
  assert.match(html,/4、6、7\+ 触发/);
  assert.match(html,/总球≥4：2\/3 对 无样本；恰好 4 球：1\/3 对 无样本/);
  assert.match(html,/同组合 3 场/);
  prices['6'] = '<img onerror=1>';
  const partial = ui.renderMatch(view(m));
  assert.match(partial,/报价不全/);
  assert.doesNotMatch(partial,/同组合 3 场|<img|按原报价回看/);
});

test('low zero quote shows distinct sample denominators and missing scoring evidence', () => {
  const m = clone(match), p = m.prediction;
  p.score_comparison = {zero_below_11:true,one_one_evidence:{home:{n:1,scored:0,conceded:1},away:{n:0}}};
  p.candidate_market_paths = [{score:'1-0',roles:['备选']}];
  p.linked_markets = {watch_bands:['0'],draw_paths:[],historical_tail:{},price_groups:{'0':'>9.5'},
    previous_league_quotes:{bands:{'0':{zero_price_review:{'<11':{n:3,under_2_5:2,nil_nil:1}}}}}};
  const html = ui.renderMatch(view(m));
  assert.match(html,/主队在主场：1 场，进过球 0 场/);
  assert.match(html,/客队在客场：无可核实样本/);
  assert.match(html,/零球 &lt;11：总球≤2 2\/3，0–0 1\/3/);
  assert.match(html,/零球 =10.5：无样本/);
  p.linked_markets.zero_below_11 = {price:10.5,under_2_5_paths:[{score:'1-0',result:'home'}]};
  const low = ui.renderMatch(view(m));
  assert.match(low,/零球 10.5 倍（低于 11）/);
  assert.match(low,/1-0 · 主胜/);
});

test('GPT roles retain separate reports, failures, gaps and escaped sources', () => {
  const m = clone(match);
  m.prediction.analysis_policy = 'score-first-v25';
  m.prediction.role_reports = Object.fromEntries(['market_history','context_risk','final'].map((role,i)=>[role,{
    provider:'gpt',role,status:{ok:i!==1,row_status:i===1?'abstain':'ok',status:i===1?'timeout':'ok'},
    report:{predicted_score:i===2?'1-1':'2-1',reason:role},evidence_gaps:['缺少初盘 <img src=x>']
  }]));
  m.prediction.quote_timeline = {records:[{source_url:'https://www.sporttery.cn/results',captured_at:'2026-09-19T08:00:00Z'},
    {source_url:'javascript:alert(1)'}, {source_url:'https://user:secret@example.com/'}]};
  const html = ui.renderMatch(view(m));
  for (const label of ['GPT 盘口与历史分析','GPT 近况与风险分析','GPT 终审','证据缺口','&lt;img','www.sporttery.cn','noopener noreferrer']) assert.ok(html.includes(label));
  assert.doesNotMatch(html, /Grok|Gemini|<img|href="javascript:|href="https:\/\/user:/);
  const roles = ui.models(m.prediction);
  assert.equal(roles[0].score,'2-1'); assert.equal(roles[1].score,null); assert.equal(roles[2].score,'1-1');
  const run = ui.renderRun({runtime:{ai_run:{provider:'gpt',roles:['market_history','context_risk','final'],
    total_matches:1,successful_matches:1,request_count:'<img src=x>'}}},[]);
  assert.doesNotMatch(run,/Grok|Gemini|<img/);
});

test('panel shows two analysts and actual final referee independently', () => {
  const p = {predicted_score:'2-1', gpt_score:'1-0', grok_score:'1-1', gemini_score:'2-1', ai_call_status:{gpt:{phase1:{ok:true,row_status:'ok'}},grok:{phase1:{ok:true,row_status:'ok'}},gemini:{final:{ok:true,row_status:'ok'}}}};
  assert.equal(ui.models(p).find(m=>m.name==='gemini').score, '2-1');
  assert.match(ui.renderModels(p), /终审/);
  p.ai_call_status.gemini.final.ok = false;
  assert.equal(ui.models(p).find(m=>m.name==='gemini').score, null);
  assert.equal(ui.models(p).find(m=>m.name==='gpt').score, '1-0');
});

test('run coverage distinguishes partial prediction from completed execution', () => {
  const html = ui.renderRun({runtime:{ai_run:{run_mode:'panel',run_status:'partial',total_matches:42,successful_matches:2,request_count:9,max_calls:180,cache_hits:0}}}, []);
  for (const s of ['部分完成','2 / 42','GPT','Grok','Gemini']) assert.ok(html.includes(s), s);
});

test('market-only tail scores are not model risk predictions', () => {
  const m = view({...match, prediction:{...match.prediction, risk_score_candidates:[], reason:'', all_tail_scores:['5-0']}});
  assert.equal(ui.filterMatches([m],{status:'risk'}).length, 0);
  assert.match(ui.renderMatch(m), /盘口尾部观察/);
});

test('legacy fixture: all 26 matches retained, today bucket does not mean today', () => {
  const d = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/legacy_missing_identity.json'), 'utf8'));
  const rows = ui.getMatches(d).map((m, i) => ui.normalizeMatch(m, d, now, i));
  assert.equal(rows.length, 26);
  assert.equal(rows.filter(m => m.today).length, 0);
  assert.equal(rows.filter(m => m.eligible).length, 0);
  assert.equal(rows.filter(m => m.state === 'stale').length, 26);
});

test('stale snapshot, started game, missing timezone and future snapshot all block recommendations', () => {
  const m = clone(match);
  m.prediction.recommend_gate_pass = true;
  m.prediction.recommendation_tier = 'A';
  m.prediction.recommendation = { tier:'A', is_recommended: true, bet_action: 'main' };
  assert.equal(view(m).eligible, true);
  assert.equal(view(m, { update_time: '2026-09-17 12:00:00' }).eligible, false);
  assert.equal(view(m, snapshot, Date.parse(m.kickoff_at)).eligible, false);
  delete m.kickoff_at;
  assert.equal(view(m).state, 'unknown');
  assert.equal(view(m).eligible, false);
  m.kickoff_at = '2026-09-19T20:00:00';
  assert.equal(view(m).eligible, false);
  m.kickoff_at = match.kickoff_at;
  assert.equal(view(m, { update_time: '2026-09-20 12:00:00' }).eligible, false);
  m.prediction.prematch_status = 'already_started';
  assert.equal(view(m).eligible, false);
});

test('Beijing date follows aware kickoff across midnight, not bucket or conflicting date', () => {
  const m = clone(match);
  m.date = '2026-09-18';
  m.kickoff_at = '2026-09-18T16:30:00Z';
  assert.equal(view(m).today, true);
});

test('unknown probabilities stay missing; zeros kept; percentages are not renormalized', () => {
  for (const p of [{}, { home_win_pct: null, draw_pct: null, away_win_pct: null }, { direction_probs: { home: 50, draw: 50 } }, { direction_probs: { home: '', draw: false, away: 100 } }, { direction_probs: { home: -5, draw: 25, away: 80 } }, { direction_probs: { home: 0, draw: 0, away: 0 } }]) assert.equal(ui.probabilities(p), null);
  assert.equal(JSON.stringify(ui.probabilities({ direction_probs: { home: 0, draw: 25, away: 75 } })), '[0,25,75]');
  assert.equal(JSON.stringify(ui.probabilities({ home_win_pct: 45, draw_pct: 28, away_win_pct: 27 })), '[45,28,27]');
  assert.equal(ui.probabilities({ direction_probs: { home: null, draw: null, away: null }, home_win_pct: 33, draw_pct: 33, away_win_pct: 34 }), null);
  assert.match(ui.renderMatch(view()), /胜平负概率未提供/);
});

test('failed/missing models never inherit final score, even if critic succeeded', () => {
  const p = { predicted_score: '3-1', gpt_score: '3-1', gpt_analysis: '该模型本轮未返回可展示分析', ai_call_status: { gpt: { phase1: { ok: false, status: 'http_524' }, critic: { ok: true, status: 'ok' }, last_status: 'ok' } } };
  const models = ui.models(p);
  assert.equal(models.find(m => m.name === 'gpt').score, null);
  assert.equal(models.find(m => m.name === 'grok').score, null);
  assert.equal(models.find(m => m.name === 'gemini').score, null);
  const html = ui.renderModels(p);
  assert.doesNotMatch(html, /model-score[^>]*>3-1/);
  assert.match(html, /http_524/);
});

test('single_pass reports model, cache, row abstention and budget status truthfully', () => {
  const p = { predicted_score: '2-1', final_direction: 'home', ai_call_status: { gemini: { single_pass: { ok: true, status: 'ok', model: 'fixture-model', cache_hit: true, row_status: 'ok' } } } };
  assert.match(ui.renderModels(p), /单模型单次分析/);
  assert.match(ui.renderModels(p), /fixture-model/);
  assert.match(ui.renderModels(p), /缓存命中/);
  assert.doesNotMatch(ui.renderModels(p), /三模型共识/);
  assert.equal(ui.models(p).find(m => m.name === 'gemini').score, '2-1');
  p.ai_call_status.gemini.single_pass.row_status = 'abstain';
  assert.equal(ui.models(p).find(m => m.name === 'gemini').score, null);
  p.ai_call_status.gemini.single_pass = { ok: false, status: 'run_call_budget_exhausted', row_status: 'abstain' };
  assert.match(ui.renderModels(p), /已达本轮调用预算/);
});

test('D tier, risk candidates, prose side scores survive combined filtering', () => {
  const rows = [view(), view({ ...match, id: 2, league: '德甲', prediction: { predicted_score: '1-0', recommendation_tier: 'A' } })];
  const filtered = ui.filterMatches(rows, { league: '英超', tier: 'D', status: 'risk' });
  assert.equal(filtered.length, 1);
  const html = ui.renderMatch(filtered[0]);
  for (const s of ['2-1', '1-2', '2-2', '副文保留', '风险 D']) assert.ok(html.includes(s), s);
  assert.equal(ui.filterMatches(rows, { search: '主队', tier: 'D' }).length, 1);
});

test('risk filtering and sorting use structured scores while retaining prose', () => {
  const mixed = view({ ...match, prediction: { ...match.prediction, reason: '副文提及2-2、3-3、0-0' } });
  const proseOnly = view({ ...match, id: 2, prediction: { ...mixed.p, risk_score_candidates: [] } });
  const structuredOnly = view({ ...match, id: 3, prediction: { ...match.prediction, risk_score_candidates: ['0-1', '1-3'], reason: '' } });
  const rows = [proseOnly, mixed, structuredOnly];
  const filtered = ui.filterMatches(rows, { status: 'risk' });
  assert.deepEqual(Array.from(filtered, m => m.raw.id), [1, 3]);
  assert.match(ui.renderMatch(filtered[0]), /副文提及2-2、3-3、0-0/);
  assert.deepEqual(Array.from(ui.filterMatches(rows, { sort: 'risk' }), m => m.raw.id), [3, 1, 2]);
});

test('league_context contract renders fact envelopes, both teams, signed gaps and provenance', () => {
  const fact = (value, status = 'observed') => ({ value, status, reason: null, sources: [{ source: 'fixture-source', source_url: 'https://example.test/table', captured_at: '2026-09-19T06:00:00Z', league_id: 39, season: 2026 }] });
  const lc = { version: 1, league: '英超', season: fact(2026), stage: fact('early', 'derived'), round: fact(4), total_rounds: fact(38), home: { rank: fact(2), points: fact(9), remaining_matches: fact(35), title_gap: fact(0), europe_gap: fact(-3), relegation_cushion: fact(8), rest_days: fact(3.5), rotation: { value: 'unknown', status: 'unknown', sources: [], reason: 'no_sourced_rotation_evidence' } }, away: { points: fact(4), motivation: { value: 'unknown', status: 'unknown', sources: [], reason: 'points_do_not_prove_intent' } }, note: '分差不代表战意' };
  const html = ui.renderLeagueContext(lc);
  for (const s of ['赛季', '赛季初段', '主队', '客队', '欧战分差', '-3', 'fixture-source', '2026-09-19T06:00:00Z', '未知', '分差不代表战意']) assert.ok(html.includes(s), s);
  assert.doesNotMatch(html, /\[object Object\]/);
});

test('untrusted text is escaped and core audit/odds/reasons are retained', () => {
  const m = clone(match);
  m.home_team = '<img src=x onerror=alert(1)>';
  m.prediction.anchor_audit = { zero_zero: '零比零审计' };
  m.prediction.bookmaker_cross_audit = { bookmaker_intent: '公司交叉审计' };
  m.prediction.top3 = [{ score: '2-2', prob: null, logic: '候选比分理由' }];
  const html = ui.renderMatch(view(m));
  assert.doesNotMatch(html, /<img/);
  for (const s of ['&lt;img', '零比零审计', '公司交叉审计', '候选比分理由']) assert.ok(html.includes(s));
});


test('full card separates structured risk from prose and preserves overlap', () => {
  const m = clone(match);
  m.prediction.reason = '副文还提及1-2与2-2，不能因此认作推荐。';
  const html = ui.renderMatch(view(m));
  const summary = html.split('<div class="reason-preview">')[0];
  const risk = summary.match(/<section class="risk-summary">([\s\S]*?)<\/section>/)[1];
  const prose = summary.match(/<section class="prose-summary">([\s\S]*?)<\/section>/)[1];
  assert.match(risk, /1-2/);
  assert.doesNotMatch(risk, /2-2/);
  assert.match(prose, /1-2/);
  assert.match(prose, /2-2/);
  assert.match(html, /副文还提及1-2与2-2/);
  assert.match(html, /class="analysis-details"/);
  assert.doesNotMatch(html, /class="analysis-details" open/);
  assert.ok(html.indexOf('class="primary-score"') < html.indexOf('class="technical-details"'));
});

test('featured cards require actionable state and show at most four current matches', () => {
  const good = clone(match);
  Object.assign(good.prediction, {recommend_gate_pass:true, recommendation_tier:'A',
    recommendation:{tier:'A',is_recommended:true,bet_action:'main'}});
  assert.equal(view(good).eligible, true);
  for (const action of ['observe','no_bet','',null]) {
    const bad = clone(good); bad.prediction.recommendation.bet_action = action;
    assert.equal(view(bad).eligible, false, String(action));
  }
  for (const tier of ['C','D']) {
    const bad = clone(good); bad.prediction.recommendation.tier = tier;
    assert.equal(view(bad).eligible, false, tier);
  }
  const rows = Array.from({length:6}, (_,i)=>ui.normalizeMatch(good,snapshot,now,i));
  assert.equal((ui.renderWatchlist(rows).match(/class="featured-card"/g) || []).length, 4);
  assert.match(ui.renderWatchlist([view()]), /暂无当前可关注比赛/);
});

test('ordered evidence and complete model reasons are visible before technical accordion', () => {
  const m = clone(match);
  Object.assign(m.prediction, {analysis_policy:'score-first-v24',
    reading_summary:{context:'首发未知',goal_band:'2至3球',market_alignment:'总球分歧',
      candidate_comparison:'<img src=x>',verdict:'终审保留反击风险'},
    ai_call_status:{gpt:{phase1:{ok:true,row_status:'ok'}}},gpt_score:'2-1',gpt_analysis:'完整初审理由'});
  const html = ui.renderMatch(view(m));
  const visible = html.split('<details class="analysis-details">')[0];
  for (const phrase of ['首发未知','2至3球','总球分歧','&lt;img','终审保留反击风险','完整初审理由']) assert.ok(visible.includes(phrase), phrase);
  assert.doesNotMatch(visible, /<img/);
  assert.match(ui.renderMatch(view()), /旧版未记录分步摘要/);
  m.prediction.direction_probs = {home:60,draw:20,away:20};
  assert.doesNotMatch(ui.renderMatch(view(m)), /主 60%/);
});

test('expanded evidence is readable without exposing raw JSON by default', () => {
  const m = clone(match);
  m.prediction.market_interpretation = { one_x_two:'胜平负解释', handicap:'让球解释' };
  const html = ui.renderMatch(view(m));
  const evidence = html.split('<details class="technical-details">')[0];
  assert.match(evidence, /<dt>胜平负<\/dt>/);
  assert.match(evidence, /胜平负解释/);
  assert.doesNotMatch(evidence, /<pre/);
  assert.match(html, /查看原始数据/);
});

test('score policy shows market costs and falsifiable risk without result probabilities', () => {
  const m = clone(match);
  Object.assign(m.prediction, {analysis_policy:'score-first-v23',direction_probs:{home:60,draw:20,away:20},
    market_margin_audit:{result_market:{overround_pct:8.3333,theoretical_hold_pct:7.6923}},
    market_risk_audit:{status:'hypothesis',alternative_explanations:['正常风控'],counterevidence:['<script>bad</script>']}});
  m.odds_movement = {home:'legacy-direction-hint'};
  const html = ui.renderMatch(view(m)).split('<details class="technical-details">')[0];
  for (const s of ['报价成本核验','理论留存率','7.6923','盘口风险假设与反证','待验证假设','正常风控','反证','比分情景分析']) assert.ok(html.includes(s), s);
  assert.doesNotMatch(html, /主 60%|legacy-direction-hint|<script>/);
});

test('company observations expose their source and dated prices only when available', () => {
  const m = clone(match);
  assert.ok(!ui.renderMatch(view(m)).includes('球探公司胜平负观测'));
  m.prediction.titan_1x2 = {source:'titan007', source_url:'https://txt.titan007.com/1x2/123.js',
    schedule_url:'https://bf.titan007.com/football/Next_20261211.htm',
    quotes:[{bookmaker:'Bet 365',home:1.45,draw:4.2,away:8,history:[{quoted_at:'2026-12-10T08:52:00Z',draw:4.25}]}]};
  const html = ui.renderMatch(view(m)).split('<details class="technical-details">')[0];
  for (const text of ['球探公司胜平负观测','Bet 365','4.25','2026-12-10T08:52:00Z','href="https://txt.titan007.com','href="https://bf.titan007.com']) assert.ok(html.includes(text), text);
});

test('a promoted secondary score exposes its original primary and paired history', () => {
  const m = clone(match);
  m.prediction.score_scenarios = {primary:'1-1',gpt:'2-0',selection:'referee_text',status:'promoted_challenger',
    secondary_review:{baseline:'2-0',selected_method:'referee_text',
      candidates:{referee_text:{score:'1-1',reason:'压上后失位 <script>bad</script>'}},
      counts:{referee_text:{samples:18,gained:6,lost:0}}}};
  const html = ui.renderMatch(view(m)).split('<details class="technical-details">')[0];
  for (const text of ['终审副选升为主线','原主线 2-0 → 1-1','同场比较 18 场','换对 6、换错 0','原备选已列为主线']) assert.ok(html.includes(text), text);
  assert.ok(!html.includes('<script>bad</script>'));
});

test('v29 matrix shows all 64 published cells and preserves GPT attribution', () => {
  const m = clone(match);
  m.prediction.joint_matrix_audit = {
    matrix: Array.from({length:8}, () => Array(8).fill(1/64)),
    matrix_policy:'joint-matrix-v29', matrix_top_scores:[{score:'0-0',prob:1/64}],
    incoherence:0.1, markets_used:['正确比分'], matrix_btts_prob:0.4
  };
  m.prediction.score_refine_audit = {ai_score:'2-1', final_score:'1-1', changed:true};
  m.prediction.predicted_score = '1-1';
  const html = ui.renderMatch(view(m));
  assert.equal((html.match(/<td class="jm-c /g) || []).length, 64);
  assert.match(html, /title="7-7 1.6%"/);
  assert.match(html, /GPT 终审依据/);
});

test('v30 renders the priced alternative and a common settled denominator safely', () => {
  const m = clone(match);
  m.prediction.score_scenarios = {primary:'2-1',selection:'gpt',challenger:{
    kind:'逆向结果',score:'0-1',quoted_odds:10,trigger:'<script>risk</script>',invalidation:'价格变化'}};
  const html = ui.renderMatch(view(m));
  assert.match(html, /赛前比分情景/);
  assert.match(html, /0-1/);
  assert.match(html, /&lt;script&gt;risk/);
  const run = ui.renderRun({runtime:{scenario_review:{samples:3,hits:{primary:1,gpt:0,challenger:1},pending:2,unpaired:0}}}, []);
  assert.match(run, /同组已结算 3 场/);
});

test('settlement attributes each score to its first lock and labels legacy DNA', () => {
  const m = clone(match);
  const g = {primary:'2-1', gpt:'2-1', challenger:'2-2', risk_scores:['1-2','2-2'], actual_score:'2-2',
    source_url:'https://example.org/result', observed_at:'2025-01-02T00:00:00Z'};
  m.prediction.team_dna_analysis = {home_dna:{playstyle:'unknown',signature_scores:['2-1']},
    away_dna:{playstyle:'attacking',signature_scores:['3-2','2-2']}};
  const html = ui.renderMatch({...view(m),settled:g});
  for (const label of ['首次锁档主线 2-1 未命中','正式备选 2-2 命中','结构化风险 1-2、2-2 命中','缺球队档案','静态模板','旧版未记录同主客场样本数']) {
    assert.ok(html.includes(label), label);
  }
});

test('a low 7+ price shows conditional scores separately from exact risk predictions', () => {
  const m = clone(match);
  m.prediction.linked_markets = {watch_bands:['7+'],seven_plus_paths:[
    {score:'4-3', result:'home', handicap:'home_cover', score_odds:null},
    {score:'2-5', result:'away', handicap:'away_cover', score_odds:55}
  ]};
  const html = ui.renderMatch(view(m));
  assert.match(html, /4-3 · 主胜 · 让胜 · 比分报价 未取得/);
  assert.match(html, /2-5 · 客胜 · 让负 · 比分报价 55/);
  assert.ok(!view(m).risks.some(v=>v.score==='4-3' || v.score==='2-5'));
});

test('five-market comparison labels aggregate odds and missing half-time quotes', () => {
  const m=clone(match);
  m.prediction.candidate_market_paths=[{score:'3-5',score_selection:'负其他',selection_odds:60,
    result:'away',total:'7+',handicap:'away_cover',possible_half_full_time:{sf:65,pf:null,ff:23},roles:['风险比分']}];
  const html=ui.renderMatch(view(m));
  assert.match(html,/3-5<\/strong> · 风险比分 · 负其他 60/);
  assert.match(html,/胜\/负 65、平\/负 缺报价、负\/负 23/);
});

test('zero is visible as an audited score and earns a secondary slot only when selected', () => {
  const m = clone(match);
  m.prediction.analysis_policy = 'score-first-v30';
  m.prediction.anchor_audit = {zero_zero:'弱留 <观察>'};
  assert.match(ui.renderMatch(view(m)), /0-0 核对 · 未入选<\/strong> · 弱留 &lt;观察&gt;/);
  m.prediction.top3 = [{score:'2-1'},{score:'0：0',logic:'双方受限'},{score:'0-0'}];
  const html = ui.renderMatch(view(m));
  assert.match(html, /0-0 核对 · 前三次选/);
  assert.match(html, /前三候选中的次选 · 0-0（双方受限）<\/p>/);
});

test('settled historical tiers use original quotes and retain fixtures absent from the live list', () => {
  const m=clone(match);
  m.prediction.linked_markets={watch_bands:[]};
  const game={home_team:'马竞',away_team:'贝蒂斯',actual_score:'5-6',primary:'2-1',challenger:'3-1',
    source_url:'https://example.org/result',linked_markets:{watch_bands:['7+'],seven_plus_paths:[],
      price_groups:{'7+':'15≤价<23'},historical_tail:{code_matches:['5','6','7+'],prices:{'5':7.3,'6':12,'7+':17}}}};
  assert.match(ui.renderMatch({...view(m),settled:game}),/15≤价&lt;23.*7\+ 球 @17/);
  m.prediction.linked_markets = {...game.linked_markets,historical_tail:{code_matches:['7+'],prices:{'7+':21}}};
  const latest = ui.renderMatch({...view(m),settled:game});
  assert.match(latest,/报价观察 · 页面快照.*7\+ 球 @21/);
  assert.doesNotMatch(latest,/7\+ 球 @17/);
  assert.match(ui.renderRun({runtime:{scenario_review:{games:[game]}}},[]),/马竞 · 贝蒂斯.*5-6/);
});

test('matrix mode identifies the top cell, not the separate challenger, and keeps historical attribution', () => {
  const m=clone(match), p=m.prediction;
  p.score_scenarios={selection:'matrix_mode',gpt:'2-1',primary:'2-1',challenger:{score:'0-1',kind:'逆向结果'},
    secondary_review:{candidates:{referee_text:{score:'1-0'}}}};
  p.joint_matrix_audit={matrix_top_scores:[{score:'2-1',prob:.2}],incoherence:.11};
  p.next_schedule={home:{opponent:'<img src=x onerror=alert(1)>',hours_after_kickoff:74}};
  p.score_comparison={one_one_evidence:{home:{n:3,scored:0,conceded:1},away:{n:0}}};
  p.market_quotes={total_goals:{'0':11,'4':5.24,'5':10,'6':13,'7+':23}};
  const html=ui.renderMatch(view(m));
  assert.match(html,/GPT 终审与矩阵同分/);
  assert.match(html,/矩阵首位<\/small><strong>2-1/);
  assert.match(html,/终审点名次选<\/small><strong>1-0/);
  assert.match(html,/正式备选 0-1/);
  assert.match(html,/3 场 · 有进球 0 场/);
  assert.match(html,/无可核实样本/);
  assert.match(html,/&lt;img src=x/);
  assert.doesNotMatch(html,/<img src=x|矩阵调整|矩阵接管/);
  assert.equal((html.match(/class="price-on"/g)||[]).length,1);
  p.predicted_score='未定义';
  assert.doesNotMatch(ui.renderMatch(view(m)),/decision-brief|NaN 球/);
});

test('model labels come from the saved run, with explicit cache and response status', () => {
  const batch={ok:true,model:'gpt-6-astra',ai_name:'gpt'};
  const d={runtime:{ai_run:{roles:['final'],provider:'gpt',batches:[batch]}}};
  const html=()=>ui.renderRun(d,[view()]);
  assert.match(html(),/gpt-6-astra.*接口未记录回传型号/);
  assert.doesNotMatch(html(),/6\.3-astra/);
  Object.assign(batch,{model:'gpt-6.3-astra',response_model:'gpt-6-astra',cache_hit:true});
  assert.match(html(),/缓存记录模型.*接口回传 gpt-6-astra.*请求与回传型号不同/);
  batch.response_model='<svg onload=bad()>';
  assert.doesNotMatch(html(),/<svg onload/);
});

test('a rejected matrix switch cannot be presented as the primary score or additional risk hit', () => {
  const m=clone(match),p=m.prediction;
  p.score_scenarios={selection:'gpt',gpt:'2-1',primary:'2-1',matrix_veto:{score:'1-1'}};
  p.risk_score_candidates=[{score:'2：1',reason:'same'}];
  p.reason='';
  const item=view(m);
  assert.match(ui.renderMatch(item), /保留 GPT 原判 · 矩阵改平依据不足/);
  assert.equal(ui.filterMatches([item],{status:'risk'}).length,0);
});


test('round compares the same fixtures, keeps first-lock rank and excludes quote-only scores', () => {
  const m=clone(match), p=m.prediction;
  p.predicted_score='1-1'; p.top3=[{score:'1-1'},{score:'1：0'},{score:'0-0'}];
  p.referee_comparisons=[{original:{score:'1-1'},alternatives:[{score:'3-2',checks:['higher_total'],score_odds:'<img onerror=bad>'}]}];
  const g={league:m.league,home_team:m.home_team,away_team:m.away_team,kickoff_at:m.kickoff_at,
    primary:'1-0',actual_score:'1-0',period:'90min',half_time_score:'0-0',home_handicap:-1,handicap_result:'draw',
    observed_at:'2026-09-19T14:00:00Z',ranked_alternatives:['1-1','2-1']};
  const d={...snapshot,runtime:{scenario_review:{games:[g]}}};
  const get=()=>view(m,d,Date.parse('2026-09-19T15:00:00Z'));
  assert.equal(ui.renderRound([view(m,d)]),'');
  const html=ui.renderRound([get()]);
  assert.match(html,/首次锁档.*主线 1\/1.*页面快照.*主线 0\/1/);
  assert.match(html,/改判丢失比分.*第 2 位命中.*-1 让平.*半全场 平胜/);
  g.actual_score='3-2';
  assert.equal((ui.renderRound([get()]).match(/前三未中/g)||[]).length,2);
  assert.match(ui.renderRound([get()]),/仅报价对照/);
  p.risk_score_candidates=[{score:'3：2',reason:'追分'}];
  assert.match(ui.renderRound([get()]),/风险栏命中/);
  assert.doesNotMatch(ui.renderRound([get()]),/仅报价对照/);
  p.is_abstain=true;
  assert.doesNotMatch(ui.renderRound([get()]),/风险栏命中|仅报价对照/);
  p.is_abstain=false;
  assert.doesNotMatch(ui.renderMatch(get()),/<img onerror/);
  g.period='penalties';
  assert.equal(ui.renderRound([get()]),'');
});

test('goal ranges use counts from both price groups, never average rates or treat missing as zero', () => {
  const review = {price_groups_review:{
    '0':{near:{n:3,small:2,exact:0},above:{n:7,small:6,exact:2},off:{n:15,small:7,exact:1}},
    '7+':{lt13:{n:4,five_six:1,exact:2},'13to23':{n:2,five_six:1,exact:0}}
  }};
  const html = ui.renderRun({runtime:{scenario_review:review}},[]);
  assert.match(html,/≤2 球 8\/10 对 7\/15；0-0 2\/10 对 1\/15/);
  assert.match(html,/5–6 球 2\/6 对 无样本；至少 7 球 2\/6 对 无样本/);
  assert.doesNotMatch(html,/NaN|低于 5.25/);
});

test('v34 distinguishes 0 hits from no games and resolved schedule gaps from missing ones',()=>{
  const m=clone(match),p=m.prediction;
  p.adaptive_lines={version:'v31',context:{table:{source:'espn',season:2026,source_url:'https://example.com/table',captured_at:'2026-09-10T12:00:00Z'}}};
  p.official_comparison={source:'sporttery',source_url:'https://example.com/quotes',line_changed:true,captured_at:'2026-09-10T11:00:00Z'};
  p.score_scenarios={transition_review:{version:'score-transition-v34',baseline:'2-1',action:'keep',comparisons:[{score:'3-1',blocked:'未确认',paths:{home:{target:3,attack:{hits:2,n:4},against:{hits:0,n:2}},away:{target:1,attack:{hits:null,n:0}}}}]}};
  const html=ui.renderMatch(view(m));
  for(const t of ['ESPN 同赛事积分榜','让球值不同','本方 2/4','对手失球 0/2','本方 未知']) assert.ok(html.includes(t),t);
  const run=ui.renderRun({runtime:{schedule:{sporttery:{status:'checked',matched:12,added:['007'],missing:[{match_num:'007'}],unresolved:[]}}}},[]);
  assert.match(run,/补齐 1 场/);assert.doesNotMatch(run,/缺失场次/);
});

test('v33 distinguishes pricing, unconfirmed mentions and concentration from a prediction',()=>{
  const m=clone(match),p=m.prediction;
  p.adaptive_lines={version:'v31',decision:{action:'compare_only',reason:'never-print-this'},context:{}};
  p.score_scenarios={primary:'2-1',gpt:'2-1',selection:'gpt',transition_review:{version:'score-transition-v33',reviewed:true,
    baseline:'2-1',action:'keep',reason:'保留',weight_0_2:.3,weight_4_plus:.45,cautions:{home:{mentions:7}},excluded:['<img src=x>'],
    comparisons:[{score:'3-1',selection:'3-1',quote:9,total:'4',handicap:'让胜',handicap_odds:2.08,reason:'<svg onload=x>',blocked:'支持不足'}]}};
  const html=ui.renderMatch(view(m));
  for(const text of ['4+ 球 45.0%','伤停提及 7 条','缺阵人数待核','支持不足','&lt;img','&lt;svg']) assert.ok(html.includes(text),text);
  assert.doesNotMatch(html,/<img src=x>|<svg onload/);
  const run=ui.renderRun({runtime:{score_distribution:{n:6,reviewed:6,common:5,four_plus:0,changed:1,held:2,warnings:['<img src=x>']}}},[]);
  assert.match(run,/暂停精选：2 场/);assert.match(run,/集中提醒/);assert.doesNotMatch(run,/<img src=x>/);
});

test('v32 promotion explains source, settlement, invalidation, and supersedes the earlier order',()=>{
  const m=clone(match),p=m.prediction;
  p.predicted_score='4-0';p.adaptive_lines={version:'v31',decision:{reason:'obsolete-third'},context:{}};
  p.score_scenarios={primary:'4-0',gpt:'3-0',selection:'score_transition',transition_review:{version:'score-transition-v32',
    baseline:'3-0',action:'promote',origin:'风险',chosen:'4-0',reason:'三四球接近',invalidation:'轮换 <svg onload=x>',
    comparisons:[{score:'4-0',selection:'4-0',quote:9,total:'4',handicap:'让胜',handicap_odds:2.08,trigger:'<script>bad</script>'}],asian_books:['<img src=x>']}};
  const html=ui.renderMatch(view(m));
  for(const text of ['风险升为主线 · 3-0 → 4-0','让胜 @ 2.08','失效条件：轮换','三四球接近','GPT 原判']) assert.ok(html.includes(text));
  assert.doesNotMatch(html.split('<details class="technical-details">')[0],/obsolete-third/);
  assert.doesNotMatch(html,/<script>|<svg onload|<img src=x>/);
});

test('v31 ties late starters to the same early record and escapes names and descriptions',()=>{
  const m=clone(match);
  m.match_id='wencai:1';m.captured_at='2026-09-19T04:00:00Z';
  m.prediction.adaptive_lines={version:'v31',ranges:{'6+':.33},bands:{},context:{table:{home:{rank:3,points:9}},teams:{home:{missing_players:['<i>name</i>']}}}};
  const late={...m,early_capture:m.captured_at,checked_at:'2026-09-19T07:59:59Z',minutes:60,late_lineup_diff:{home:{start:['<svg onload=alert(1)>']}}};
  const html=ui.renderMatch(view(m,{...snapshot,lateMatches:[late]}));
  assert.match(html,/33.0%/);assert.match(html,/已更新临场/);assert.match(html,/第 3 位/);
  m.prediction.adaptive_lines.goal_curve={centre:3.47,mode:3};
  m.prediction.adaptive_lines.goal_ladder={peak_hits:['4'],peaks:{'4':{over:4.05,cut:4.15,test:{same:4,n:13},status:'supported'}},crossings:[{from:'<i>4</i>',to:5}]};
  const peaks=ui.renderMatch(view(m));
  assert.match(peaks,/本场落入/);assert.ok(peaks.includes('4/13'));assert.match(peaks,/重心 3.47/);assert.doesNotMatch(peaks,/<i>4/);
  assert.doesNotMatch(html,/<svg onload|<i>name/);
  assert.doesNotMatch(ui.renderMatch(view(m,{...snapshot,lateMatches:[{...late,early_capture:'different'}]})),/已更新临场/);
});


test('v36 ranks original alternatives separately and escapes external book data',()=>{
  const m=clone(match),p=m.prediction;
  p.top3=[{score:'2-1'},{score:'0-0'},{score:'3-2'}];
  p.market_lens={meaning:'相对定价',public:{tracks_price:true},asian:[{book:'<svg onload=bad>'}]};
  p.score_scenarios={transition_review:{version:'score-transition-v36',baseline:'2-1',reason:'保留原判',comparisons:[]}};
  const html=ui.renderMatch(view(m));
  assert.match(html,/第二比分.*0-0.*第三比分.*3-2.*前三外风险.*1-2/);
  assert.match(html,/不超过 1 个百分点/);assert.match(html,/保留原判/);
  assert.doesNotMatch(html,/<svg onload/);
  const run=ui.renderRun({runtime:{scenario_review:{v36_first_locks:{settled:5,gained:1,lost:2}}}},[]);
  assert.match(run,/v36 真实首锁.*换对 1，换错 2/);
});

test('v37 card and summary rank the combined 5+ bracket consistently; legacy keeps split brackets',()=>{
  const m=clone(match), p=m.prediction;
  p.analysis_policy='score-first-v37';
  p.adaptive_lines={version:'v31',ranges:{'0–2':.25799,'3–4':.44179,'5':.16,'6+':.14022}};
  p.goal_pressure={status:'ready',goal_range:{label:'3-4',gap_pp:14.16,weights:{'0-2':.25799,'3-4':.44179,'5+':.30022}}};
  p.path_review={margin:2,ceiling:6};
  const html=ui.renderMatch(view(m));
  assert.match(html,/总球区间 3-4 球/);
  assert.ok(html.includes('3-4 球 44.2% · 5+ 球 30.0%'));
  p.goal_pressure={status:'incomplete'};
  assert.ok(ui.renderMatch(view(m)).includes('进球区间 · 报价占比</small><strong>报价不全'));
  p.analysis_policy='score-first-v36';
  assert.ok(ui.renderMatch(view(m)).includes('3–4 球 44.2% · 0–2 球 25.8%'));
});

test('same-book observation and both lineups stay separate from timed markets',()=>{
  const m=clone(match),p=m.prediction;
  p.analysis_policy='score-first-v37';
  p.adaptive_lines={version:'v31',context:{confirmed_lineup:true}};
  p.path_review={margin:1,ceiling:5,tail_only_in_risk:true};
  p.goal_pressure={status:'ready',band:'linked'};
  const proof={source:'espn',source_url:'https://site.api.espn.com/game',captured_at:'2026-09-19T04:00:00Z'};
  const team={formation:'4-2-3-1',players:Array.from({length:11},(_,i)=>({name:'<i>Player '+i+'</i>'}))};
  p.fixture_details={espn_lineups:{...proof,home:team,away:team}};
  p.market_lens={meaning:'报价',observed_book:{...proof,kind:'observation',book:'<svg onload=x>',
    h2h:{home:1.8,draw:3.5,away:4},spreads:{point:-0.5,home:1.8,away:2},totals:{point:2.5,over:1.85,under:2.1}}};
  const html=ui.renderMatch(view(m));
  for(const v of ['五球以上只在风险栏','主队 -0.5 / 总球 2.5','公司报价更新时间未知','双方首发 · 各 11 人','4-2-3-1','&lt;i&gt;Player','★★☆']) assert.ok(html.includes(v), v);
  assert.doesNotMatch(html,/<svg onload|<i>Player|★★★|缺同公司亚让与大小球/);
  team.players.pop();
  assert.doesNotMatch(ui.renderMatch(view(m)),/双方首发 · 各 11 人/);
});

test('v37 separates a range disagreement from a new pick and escapes partial form',()=>{
  const m=clone(match),p=m.prediction;
  p.analysis_policy='score-first-v37';
  p.goal_pressure={status:'ready',band:'linked',goal_range:{label:'0-2',gap_pp:0.8,weights:{'0-2':0.4,'3-4':0.392,'5+':0.208}},history:{n:9,high:4,seven:1,low:3}};
  p.path_review={margin:1,ceiling:4,first:{market_history:'1-2',context_risk:'2-1'},opposing:['market_history'],score_range:'3-4',range_conflict:true,range_alternative:'1-1',tail_gap:true};
  p.known_form={teams:{home:[{opponent:'<img onerror=bad>',venue:'away',goals_for:2,goals_against:1}]}};
  const html=ui.renderMatch(view(m));
  assert.match(html,/总球区间 0-2 球/);assert.match(html,/候选未覆盖五球以上/);
  assert.match(html,/1-2 .*2-1 · 有反向意见/);assert.match(html,/同联赛片段 1 场/);
  assert.match(html,/&lt;img onerror/);assert.doesNotMatch(html,/<img onerror/);
  p.is_abstain=true;assert.doesNotMatch(ui.renderMatch(view(m)),/paths37/);
});

test('v35 tiered headline respects verified paths, audit escaping and older snapshots',()=>{
  const m=clone(match), p=m.prediction;
  const primary=()=>ui.renderMatch(view(m)).split('<section class="primary-score">')[1].split('</section>')[0];
  assert.match(primary(),/主线比分.*2-1/);
  Object.assign(p,{primary_signal:'direction',score_display:false,gate_trace:{final_tier:'D',recommend_gate_pass:false},
    gate_log:[{gate:'weak_home_tail',reason:'<img onerror=bad>',max_tier:'D'}],partial_panel:true});
  assert.match(primary(),/胜平负方向.*主胜/); assert.doesNotMatch(primary(),/2-1/);
  const rendered=ui.renderMatch(view(m));
  assert.match(rendered,/仅一组初审可用/);assert.match(rendered,/&lt;img/);assert.doesNotMatch(rendered,/<img onerror/);
  p.primary_signal='handicap';assert.match(primary(),/胜平负方向/);
  p.linked_markets={home_handicap:-1};p.candidate_market_paths=[{score:'2-1',handicap:'draw'}];
  assert.match(primary(),/主队让球 -1.*让平/);
});
