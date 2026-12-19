'use strict';
const el = id=>document.getElementById(id);
function node(parent,tag,text,cls) {
  const x=document.createElement(tag);
  if (text!=null) x.textContent=text;
  if (cls) x.className=cls;
  parent.append(x);
  return x;
}
const time=t=>new Date(t).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});
function link(parent,url,title) {
  if (!url) return;
  const u=new URL(url);
  if (u.protocol!=='https:' || !['www.espn.com','webapi.sporttery.cn','site.api.espn.com'].includes(u.hostname)) return;
  const a=node(parent,'a',title+' ↗');a.href=u.href;a.target='_blank';a.rel='noopener noreferrer';
}
function group(parent,title,subtitle) {
  const d=node(parent,'details'),s=node(d,'summary');node(s,'span',title);node(s,'span',subtitle);
  return node(d,'section');
}
function metrics(id,stats) {
  const table=node(node(el(id),'div',null,'table'),'table');
  const h=node(table,'tr');
  for (const k of ['判断','精确','方向','总球','前三','四球识别','总球误差']) node(h,'th',k);
  for (const [key,label] of Object.entries({locked:'原始首锁',gpt:'GPT 终审',v33:'v33 重放',v34:'v34 重放'})) {
    const x=stats.methods[key],tr=node(table,'tr');
    for (const val of [label,x.exact,x.direction,x.totals,x.top3,x.high_hits+'/'+x.actual_high,x.mae.toFixed(3)]) node(tr,'td',val);
  }
}
function pathText(paths) {
  const count=x=>x?.n?x.hits+'/'+x.n:'未知';
  if (!paths) return '';
  return ['home','away'].map(side=>{
    const p=paths[side];
    return (side==='home'?'主':'客')+(p.target?'≥'+p.target:'未进球')+'：'+count(p.attack)+' / '+count(p.against);
  }).join('，');
}
function render(r) {
  const block=group(el('list'),r.num+'　'+r.home+' vs '+r.away,(r.actual?'赛果 '+r.actual+'　':'')+(r.locked?'原 '+r.locked+' → 重放 '+r.v34:'无赛前锁档'));
  if (r.actual) {
    node(block,'p','半场 '+r.half+'　90 分钟 '+r.actual+'　核验于 '+time(r.observed));
    link(block,r.url,'核实赛果');
  }
  if (!r.locked) {node(block,'p','仅补赛果，不纳入命中率分母。');return;}
  node(block,'p','原前三：'+r.locked_top.join(' / ')+'　风险：'+(r.risks.join(' / ')||'无'));
  node(block,'strong','GPT '+r.gpt+'　v33 '+r.v33+'　v34 '+r.v34);
  node(block,'p','截止 '+time(r.cutoff)+'　主队让球值 '+r.line+'　总球 0 至 7+：'+Object.values(r.prices).join(' / '));
  node(block,'p',r.reason);
  node(block,'small','近 30 天同场地：本方达到目标进球场次 / 对手相应失球场次。零球对应未进球与零封。');
  for (const c of r.compared) {
    const row=node(block,'div',null,'row');node(row,'b',c.score+' · '+c.handicap+' · '+c.origin);
    node(row,'small',(c.blocked || (r.v34===c.score?'采用':'未选'))+'　'+pathText(c.paths));
  }
}
function show(data) {
  const u=data.unmatched;
  const sat=[...data.saturday,{num:u.match_num,home:u.home_team,away:u.away_team,actual:u.actual_score,half:u.half_time_score,observed:u.observed_at,url:u.source_url}].sort((a,b)=>a.num.localeCompare(b.num));
  const all=data.weekend;
  const groups={sat,top:sat.filter(x=>x.locked!==x.actual&&x.locked_top?.includes(x.actual)),risk:sat.filter(x=>x.risks?.includes(x.actual)),high:sat.filter(x=>x.actual.split('-').reduce((n,v)=>n+Number(v),0)>=4),zero:sat.filter(x=>x.actual==='0-0'),sun:all.filter(x=>x.num.startsWith('周日')),change:all.filter(x=>x.locked!==x.v34),all};
  function filter() {
    const q=el('query').value.trim().toLowerCase();
    const items=groups[el('scope').value].filter(x=>(x.num+x.home+x.away).toLowerCase().includes(q));
    el('list').replaceChildren();el('count').textContent=items.length+' 场';items.forEach(render);
  }
  el('query').oninput=el('scope').onchange=filter;filter();
  metrics('recent',data.recent);metrics('history',data.historical);
  for (const [title,items,a,b] of [['v33 → v34',data.changes,'v33','v34'],['账本 → 内嵌快照',data.ledger_mismatches,'locked','snapshot']]) {
    node(el('diff'),'h3',title);
    for (const x of items) node(el('diff'),'p',x.home+' vs '+x.away+'　'+x[a]+' → '+x[b]+'　实际 '+x.actual);
  }
  el('stamp').textContent=time(data.official_at)+' · 15 场五玩法齐全，14 场核实同赛事积分榜。 ';
  link(el('stamp'),data.schedule_url,'体彩实时清单');
  for (const x of data.official) {
    const body=group(el('coverage'),x.num+'　'+x.home+' vs '+x.away,x.added?'后次新增 · 无原预测':'原快照已有');
    node(body,'p',x.league+' · '+time(x.kickoff)+' · 报价数 '+x.market_counts.join(' / '));
    node(body,'p','近期比赛记录：主 '+x.sample[0]+'，客 '+x.sample[1]+'。'+(x.table_at?'积分榜核验于 '+time(x.table_at):'没有同赛事积分榜。'));
    link(body,x.table_url,'ESPN 积分榜');
  }
}
fetch('source-review.json').then(r=>{if(!r.ok) throw Error();return r.json();}).then(show).catch(()=>{el('error').textContent='暂时无法读取复盘，请刷新重试。';});
