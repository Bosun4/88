'use strict';
const $ = id=>document.getElementById(id);
const el = (tag,parent,text,cls)=>{
  const node=document.createElement(tag);
  if(text!=null) node.textContent=text;
  if(cls)node.className=cls;
  parent.append(node);return node;
};
const time=stamp=>new Date(stamp).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});
const trio=o=>['home','draw','away'].map(k=>o?.[k]??'—').join(' / ');
const total=s=>s.split('-').reduce((n,v)=>n+Number(v),0);
const coverage=(parent,title,g)=>{
  const box=el('div',parent);el('small',box,title);
  el('b',box,'主选 '+g.ranks[0]+'/'+g.n+'　前三 '+g.top3+'/'+g.n);
  el('p',box,'方向 '+g.direction+'/'+g.n+' · 让球 '+g.handicap+'/'+g.handicap_n+' · 总进球 '+g.total_hits+'/'+g.n);
  el('p',box,'4+ 识别 '+g.detected+'/'+g.high+'，误报 '+g.false_alarm+' 场 · 预测 '+g.goals+' 球，实际 '+g.observed_goals+' 球');
};
function match(r){
  const box=el('details',$('matches')),head=el('summary',box);
  function slot(label,content,hit){const s=el('span',head);el('small',s,label);el('b',s,content,hit?'accent':'');}
  slot(r.num+' · '+r.league,r.home+' / '+r.away);
  slot('v34 主选',r.v34[0],r.v34[0]===r.actual);slot('v36 重排',r.v36[0],r.v36[0]===r.actual);slot('90 分钟',r.actual||'待核实');
  el('em',head,r.label||'未结算');
  const grid=el('div',box,null,'grid');
  const section=label=>{const div=el('div',grid);el('h3',div,label);return text=>el('p',div,text);};
  const a=section('A　赛前报价与证据');
  a('北京时间 · 采集 '+time(r.captured)+'，截止 '+time(r.cutoff));
  a('胜平负 '+trio(r.result)+' · 主队 '+r.line+' 球，让胜 / 平 / 负报价 '+[r.hhad.home_cover,r.hhad.draw,r.hhad.away_cover].join(' / '));
  const bars=el('div',grid.lastChild,null,'bars');
  for(const [key,value] of Object.entries(r.goals)){
    const x=el('span',bars,value);const bar=el('i',x);bar.style.height=(230/value)+'px';el('span',x,key+'球');
  }
  a('柱高按报价倒数。理论抽水（%）：胜平负 '+(r.margin.result_market??'—')+'，让球 '+(r.margin.handicap??'—')+'，总球 '+(r.margin.total_goals??'—')+'。');
  if(r.public)a('投票（%） '+trio(r.public.vote_pct)+'；减去本地报价份额（百分点） '+trio(r.public.gap_pp)+(r.public.tracks_price?'。与报价重合，不重复计票。':'。投票不代表资金量。'));
  a(r.external?'外部 '+r.external.books+' 家 · '+r.external.source+' · 凯利相对指数（主 / 平 / 客） '+trio(r.external.kelly_index)+'，仅比较定价。':'缺少多家公司报价，凯利相对指数未知。');
  a(r.asian.length?'亚让 / 大小球 · 同公司 '+r.asian.length+' 组':'没有同公司亚让与大小球配对。');
  for(const b of r.asian)a(b.book+' · 主队 '+b.spreads.point+'（主/客 '+b.spreads.home+'/'+b.spreads.away+'），总球 '+b.totals.point+'（大/小 '+b.totals.over+'/'+b.totals.under+'）');
  const b=section('B　终审与反证');
  for(const k of ['home','away']){
    const t=r.teams[k],v=t.venue_30;
    b(r[k]+'近 30 天同场地 '+v.n+' 场，未进球 '+v.blank+'，零封 '+v.clean+'，4+ '+v.four_plus+'。休息 '+(t.rest_days??'未知')+' 天；下一场 '+(t.next_opponent||'未知')+(t.next_hours?'（间隔 '+t.next_hours+' 小时）':'')+'。');
  }
  b('战意与轮换待核。'+(r.gaps.some(g=>g.includes('conflict'))?'来源存在冲突，暂停改分。':'')+(r.gaps.includes('lineups_unknown')?'没有确认首发。':''));
  b('当时终审 '+r.gpt+' · '+(r.origin||'未记录候选解释'));
  const c=section('C　原选、风险与重排');
  c('首次锁档 '+r.locked+' · v34 发布 '+r.v34.join(' / '));c('原风险 '+(r.risks.join(' / ')||'无'));
  if(r.v35)c('v35 合并后的单场快照 '+r.v35.join(' / ')+'（数据仍标 v34）');
  c('v36 重放 '+r.v36.join(' / ')+'。'+r.reason);
  for(const p of r.candidates)c(p.score+' @ '+(p.price??'无单项')+' · 总球 '+p.total+' · '+({home_cover:'让胜',draw:'让平',away_cover:'让负'}[p.handicap]||'—')+' '+p.hprice+' · '+p.decision);
  const d=section('D　常规时间结果');
  if(!r.actual){d('截至本次取数未完成核验，不计入分母。');return;}
  d('半场 '+r.half+' → 全场 '+r.actual+' · '+r.label+'。v34 总球'+(r.delta===0?'准确':(r.delta>0?'少算':'多算')+Math.abs(r.delta)+' 球')+'。');
  const pair=k=>['home','away'].map(side=>r.stats[side]?.[k]??'—').join(' : ');
  d('射门 '+pair('totalShots')+' · 射正 '+pair('shotsOnTarget')+' · 红牌 '+pair('redCards'));
  d(r.events.map(e=>e.time+' '+(r[e.side]||'')+' '+(e.kind.includes('red-card')?'红牌':e.kind==='own-goal'?'乌龙球':e.kind.includes('penalty')?'点球命中':'进球')).join('　'));
  d('赛后记录仅用于核验，未送入排序。采集 '+time(r.observed)+'。');
  if(/^https:\/\/www\.espn\.com\/soccer\/match\/_\/gameId\/\d+$/.test(r.url))el('a',grid.lastChild,'ESPN 赛果 ↗').href=r.url;
}
function render(data){
  const {rows,current,history,controls}=data;
  $('status').textContent='已核验 '+current.v34.n+' / '+rows.length+' 场 · v34 另有 '+current.risk_only+' 场只在结构化风险中命中。';
  coverage($('summary'),'v34　当日发布',current.v34);coverage($('summary'),'v36　赛后重排',current.v36);
  const show=()=>{
    const matches=rows.filter(r=>({all:true,side:['第2项命中','第3项命中'].includes(r.label),risk:r.label==='仅风险命中',outside:r.label==='候选外',change:r.v34[0]!==r.v36[0],high:r.actual&&total(r.actual)>=4,pending:!r.actual}[$('filter').value]));
    $('count').textContent=matches.length+' 场';$('matches').replaceChildren();matches.forEach(match);
  };
  $('filter').addEventListener('change',show);show();
  const block=el('div',$('history'),null,'block');
  el('h2',block,'更早的 '+history.metrics.n+' 场 · 主选和第二比分');
  el('p',block,'不同版本的赛前首锁，均有完整前三和唯一赛果。方向 '+history.metrics.direction+'/'+history.metrics.n+'；第一、二、三比分分别命中 '+history.metrics.ranks.join('、')+' 场，另有 '+history.extra_risk+' 场只在风险栏。');
  const table=el('table',block),tr=el('tr',el('thead',table));
  ['分组','场次','主选中','第二中','换向得 / 失'].forEach(t=>el('th',tr,t));
  const body=el('tbody',table);
  for(const [label,g] of Object.entries({...history.groups,...history.months})){
    const row=el('tr',body);[label,g.n,g.first,g.second,g.direction_gained+' / '+g.direction_lost].forEach(v=>el('td',row,v));
  }
  const prices=history.groups['四档同时低价'], all=history.groups['全部'];
  el('p',block,'实际至少四球：四档同时低价 '+prices.actual_high+'/'+prices.n+'，其他场次 '+(all.actual_high-prices.actual_high)+'/'+(all.n-prices.n)+'。');
  el('p',block,'分组可重叠。四档同时低价指 4、5、6、7+ 分别低于 5.25、10、13、23。换向得 / 失按全部改用第二比分核算。');
  el('p',block,'另有 '+controls.v34.n+' 场保留原终审可作规则重放，其中 '+controls.missing+' 场至少一队缺同场地记录。两版主选相差 '+controls.changed+' 场，v34 中 '+controls.v34.ranks[0]+'，v36 中 '+controls.v36.ranks[0]+'。');
  $('study').hidden=false;
}
fetch('review-v36.json').then(r=>{if(!r.ok)throw Error();return r.json();}).then(render).catch(()=>{$('status').textContent='复盘暂时无法加载，请刷新重试。';});
