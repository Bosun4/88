'use strict';
const byId = id => document.getElementById(id);
function el(name, value, cls) {
  const node = document.createElement(name);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
function bars(samples) {
  for (const [key, title] of [['early','12 月前'],['late','12 月起']]) {
    const sample = samples[key], group = el('div');
    group.append(el('b', title + ' · ' + sample.n + ' 场'));
    for (const [field, label] of [['original','原主选区间'],['market','报价区间']]) {
      const bar = el('div', undefined, 'bar'), tag = el('span', label);
      tag.append(el('b', sample[field] + ' / ' + sample.n));
      const track = el('div'), fill = el('i', undefined, field === 'market' ? 'new' : '');
      fill.style.width = (100 * sample[field] / sample.n) + '%';
      track.append(fill); bar.append(tag, track); group.append(bar);
    }
    byId('bars').append(group);
  }
}
const total = score => score.split('-').reduce((n,g)=>n+Number(g),0);
const filters = {recent:r=>r.source_url,all:()=>true, gap:r=>r.gap, conflict:r=>r.conflict,
  above:r=>total(r.actual)>r.ceiling, change:r=>r.v37[0]!==r.published[0]};
function render(rows) {
  const list = rows.filter(filters[byId('filter').value]);
  byId('status').textContent = list.length + ' 场 · 展开查看原始排名、风险和截止时间（北京时间）';
  byId('rows').replaceChildren();
  for (const r of list) {
    const box = el('details'), header = el('summary');
    function cell(label, value, cls) {
      const c = el('span'); c.append(el('small',label), el('b',value,cls)); header.append(c);
    }
    const local = value => new Date(value).toLocaleString('zh-CN', {timeZone:'Asia/Shanghai',hour12:false});
    cell(local(r.kickoff), r.home+' / '+r.away);
    cell('原主选',r.published[0]); cell('v37 重放', r.v37[0]); cell('90 分钟',r.actual,'accent');
    box.append(header);
    const details = ['原发布：'+r.published.join(' / ')+'　风险：'+(r.risk.join(' / ')||'无'),
      'v36 重放：'+r.v36.join(' / ')+'　风险：'+(r.before_risk.join(' / ')||'无'),
      'v37 重放：'+r.v37.join(' / ')+'　风险：'+(r.after_risk.join(' / ')||'无'),
      '独立区间 '+(r.range||'并列')+' 球 · 主选'+(r.conflict?'有分歧':'在区间内')+' · 候选最高 '+r.ceiling+' 球 · 赛果共 '+total(r.actual)+' 球',
      '赛前截止 '+local(r.cutoff)+' · 冻结 GPT 终审 '+r.gpt+(r.half?' · 半场 '+r.half:'')];
    for (const text of details) box.append(el('p',text));
    const prefix = 'https://www.espn.com/soccer/match/_/gameId/';
    if (typeof r.source_url==='string' && r.source_url.startsWith(prefix) && /^[0-9]+$/.test(r.source_url.slice(prefix.length))) {
      const anchor = el('a','核对 ESPN 赛果 →'); anchor.href=r.source_url;
      const p = el('p'); p.append(anchor); box.append(p);
    }
    box.append(el('p','首锁标识 '+r.id)); byId('rows').append(box);
  }
}
fetch('review-v37.json').then(r=>{if(!r.ok) throw Error(); return r.json();}).then(d=>{
  const rows = d.rows.slice().sort((a,b)=>Date.parse(b.kickoff)-Date.parse(a.kickoff));
  bars(d.original_ranks); render(rows); byId('filter').addEventListener('change',()=>render(rows));
}).catch(()=>{byId('status').textContent='逐场记录读取失败，请刷新或打开下方 JSON 文件。';});
