'use strict';
const el=id=>document.getElementById(id);
const esc=v=>String(v??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const goals=['0','1','2','3','4','5','6','7+'];
const pct=x=>(100*x).toFixed(1)+'%';
const label=i=>goals[i]??'—';
const ratio=(a,n)=>n?a+'/'+n+' · '+pct(a/n):'—';
const cell=(v,hot)=>'<td'+(hot?' class="hot"':'')+'>'+esc(v)+'</td>';
const tr=values=>'<tr>'+values.map(v=>cell(v,false)).join('')+'</tr>';
const table=(head,body)=>'<table><thead><tr>'+head.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+body.join('')+'</tbody></table>';
const settled=r=>Number.isInteger(r.actual);
const title=r=>r.kickoff_at.slice(0,10)+' · '+r.league+' · '+r.home_team+' vs '+r.away_team;
const filters={high:r=>r.curve.centre>=4,low:r=>r.curve.centre<2.5,change:r=>r.picks.probe!==r.picks.mode,
  tight:r=>r.prices[4]<=4.05,window:r=>r.prices[4]>=4.10&&r.prices[4]<=4.15,
  miss:r=>settled(r)&&Math.abs(r.picks.mode-r.actual)>1,pending:r=>!settled(r)};
let data, rows=[], scored=[];
function chart(series,axis,description,actual=null,priceAxis=false){
  const width=Math.max(300,Math.round(el('case').clientWidth)), height=width<500?213:260;
  const left=43,right=width-21,bottom=height-39,top=20;
  const max=Math.max(.2,Math.ceil(10*Math.max(...series.flatMap(s=>s.y)))/10);
  const x=i=>left+(right-left)*(priceAxis?(axis.length===1?.5:(axis[i]-axis[0])/(axis.at(-1)-axis[0])):i/7);
  const y=v=>bottom-(bottom-top)*v/max;
  const text=(a,b,t,anchor='middle')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+esc(t)+'</text>';
  let marks='';
  for(let i=0;i<=4;i++){
    const v=max*i/4;
    marks+='<line class="tick" x1="'+left+'" x2="'+right+'" y1="'+y(v)+'" y2="'+y(v)+'"/>'+text(left-6,y(v)+4,+(100*v).toFixed(1)+'%','end');
  }
  const indices=priceAxis?[...new Set(Array.from({length:width<500?4:7},(_,j)=>Math.round((axis.length-1)*j/(width<500?3:6))))]:axis.map((_,i)=>i);
  let last=-100;
  for(const i of indices){
    if(priceAxis && (x(i)-last<45 || (right-x(i)<45 && i!==axis.length-1)))continue;
    marks+=text(x(i),bottom+17,priceAxis?axis[i].toFixed(2):axis[i]);last=x(i);
  }
  marks+=text((left+right)/2,height-2,priceAxis?'报价（倍）':'总进球（球）');
  if(actual!==null)marks+='<line x1="'+x(actual)+'" x2="'+x(actual)+'" y1="'+top+'" y2="'+bottom+'" stroke="var(--c)" stroke-width="2" stroke-dasharray="5 3"/>';
  for(const s of series){
    const coords=s.y.map((v,i)=>x(i)+','+y(v));
    marks+='<polyline points="'+coords.join(' ')+'" fill="none" stroke="var(--'+s.color+')" stroke-linejoin="round" stroke-width="2.4"/>';
    marks+=s.y.map((v,i)=>'<circle class="point" cx="'+x(i)+'" cy="'+y(v)+'" r="'+(priceAxis?2:3.7)+'" fill="var(--'+s.color+')"><title>'+esc(axis[i]+' · '+s.name+' '+pct(v))+'</title></circle>').join('');
  }
  return '<div class="legend">'+series.map(s=>'<span class="'+s.color+'">'+esc(s.name)+'</span>').join('')+(actual!==null?'<span class="c">实际 '+label(actual)+' 球</span>':'')+'</div><svg role="img" aria-label="'+esc(description)+'" viewBox="0 0 '+width+' '+height+'">'+marks+'</svg>';
}
function show(index){
  const r=rows[index];el('match').selectedIndex=index;
  el('prev').disabled=index<=0;el('next').disabled=index>=rows.length-1;
  el('position').textContent=(r?index+1:0)+' / '+rows.length;
  if(!r){el('case').textContent='当前条件下没有比赛，可重置筛选。';return;}
  const c=r.curve, series=[{name:'报价权重',color:'a',y:c.mass}];
  if(r.matrix)series.push({name:'矩阵权重',color:'b',y:r.matrix});
  const facts=[['90 分钟比分',r.score??'待核实'],['最低赔档',label(c.mode)+' 球'],['曲线重心',c.centre.toFixed(2)],['峰值试验',label(r.picks.probe)+' 球']];
  const line=(name,values)=>'<tr>'+cell(name)+values.map((v,i)=>cell(v,i===r.actual)).join('')+'</tr>';
  el('case').innerHTML='<strong>'+esc(r.home_team)+' vs '+esc(r.away_team)+'</strong><div class="facts">'+facts.map(([key,v])=>'<div><small>'+key+'</small><strong>'+esc(v)+'</strong></div>').join('')+'</div>'+
    chart(series,goals,title(r)+' · 报价与矩阵',r.actual)+
    '<div class="scroll">'+table(['总球',...goals],[line('报价',r.prices.map(v=>v.toFixed(2))),line('权重',c.mass.map(pct)),...(r.matrix?[line('矩阵',r.matrix.map(pct))]:[]),line('斜率¹',['—',...c.slope.map(pct)]),line('曲率¹',['—',...c.curvature.map(pct),'—'])])+'</div>'+
    '<p>原主比分 '+esc(r.original??'无有效主推')+' · 赛前可用 '+r.prior+' 场 · '+(r.trained?'落入峰值：'+(r.peaks.map(label).join('、')||'无'):'历史不足，试验沿用最低赔档')+' · '+(r.steps.length?'衔接 '+esc(r.steps.map(s=>s.from+'→'+s.to).join('、')):'未触发衔接')+'</p>'+
    '<small>¹ 相邻权重差及二阶差，按百分点读数。开球 '+esc(r.kickoff_at.slice(0,16).replace('T',' '))+' UTC · 赛前截止 '+esc(r.cutoff.slice(0,16).replace('T',' '))+' UTC</small>';
}
function allocation(){
  const totals=goals.map((_,i)=>scored.filter(r=>r.actual===i).length);
  el('size').textContent=scored.length+' 场有赛果 · '+(rows.length-scored.length)+' 场待核';
  if(!scored.length){el('distribution').textContent='缺少可结算比赛。';return;}
  const mass=goals.map((_,i)=>scored.reduce((n,r)=>n+r.curve.mass[i],0)/scored.length);
  el('distribution').innerHTML=chart([{name:'实际频率',color:'c',y:totals.map(n=>n/scored.length)},{name:'平均报价权重',color:'a',y:mass}],goals,'各档实际频率与平均报价权重')+
    '<div class="scroll">'+table(['总球',...goals],[tr(['场次',...totals]),tr(['实际',...totals.map(n=>pct(n/scored.length))]),tr(['权重',...mass.map(pct)])])+'</div>';
}
function ladder(){
  const i=+el('target').value;
  const ticks=[...new Set(scored.map(r=>r.prices[i]))].sort((a,b)=>a-b);
  if(!ticks.length){el('ladder').textContent='缺少可结算比赛。';el('ticks').textContent='';return;}
  const at=ticks.map(p=>scored.filter(r=>r.prices[i]===p)), inside=ticks.map(p=>scored.filter(r=>r.prices[i]<=p));
  const hits=(a,t)=>a.filter(r=>r.actual===t).length;
  const lines=[{name:'不高于该价 · 本档',color:'a',y:inside.map(a=>hits(a,i)/a.length)}];
  if(i<7)lines.push({name:'不高于该价 · 下一档',color:'b',y:inside.map(a=>hits(a,i+1)/a.length)});
  el('ladder').innerHTML=chart(lines,ticks,'横轴为报价，纵轴为累计命中比例',null,true)+'<p>按当前筛选计算，从右往左收紧上限。各点样本量不同，小样本的高点容易波动。</p>';
  el('ticks').innerHTML=table(['报价','同价命中','累计命中','低于本档','本档','下一档','更高'],ticks.map((p,j)=>{
    const a=inside[j];return tr([p.toFixed(2),ratio(hits(at[j],i),at[j].length),ratio(hits(a,i),a.length),a.filter(r=>r.actual<i).length,hits(a,i),i<7?hits(a,i+1):'—',i<6?a.filter(r=>r.actual>i+1).length:'—']);
  }).reverse());
}
function methods(){
  const stats=(a,key,name)=>{const d=a.map(r=>Math.abs(r.picks[key]-r.actual));return tr([name,ratio(d.filter(v=>!v).length,d.length),ratio(d.filter(v=>v<=1).length,d.length),d.length?(d.reduce((v,t)=>v+t,0)/d.length).toFixed(3):'—']);};
  const trained=scored.filter(r=>r.trained), paired=scored.filter(r=>r.matrix), changed=scored.filter(r=>r.picks.mode!==r.picks.probe);
  el('methods').innerHTML='<div class="scroll">'+table(['方法','恰好命中','偏差 ≤ 1 档','平均绝对误差'],[
    stats(scored,'mode','最低赔档'),stats(scored,'centre','四舍五入重心'),stats(scored,'median','中位档'),stats(scored,'probe','峰值试验'),
    stats(trained,'mode','可用历史 · 最低赔'),stats(trained,'probe','可用历史 · 峰值'),stats(changed,'mode','改档场次 · 最低赔'),stats(changed,'probe','改档场次 · 峰值'),
    stats(paired,'mode','矩阵可用 · 最低赔'),stats(paired,'matrix','矩阵可用 · 矩阵')])+'</div>';
}
function update(prefer){
  const term=el('search').value.trim().toLowerCase(),lg=el('league').value,total=el('total').value, kind=filters[el('kind').value];
  rows=data.matches.filter(r=>(!term||(r.home_team+' '+r.away_team).toLowerCase().includes(term))&&(!lg||lg===r.league)&&(!total||+total===r.actual)&&(!kind||kind(r)));
  scored=rows.filter(settled);
  el('match').replaceChildren(...rows.map((r,i)=>new Option(title(r),i)));
  show(Math.max(0,rows.findIndex(r=>r.id===prefer)));
  el('list').innerHTML=table(['比赛 · UTC','比分','最低赔档','试验档','实际档','偏差'],rows.map((r,i)=>'<tr><td><button data-index="'+i+'">'+esc(title(r))+'</button></td>'+[r.score,label(r.picks.mode),label(r.picks.probe),label(r.actual),settled(r)?r.picks.mode-r.actual:null].map(v=>cell(v)).join('')+'</tr>'));
  allocation();ladder();methods();
}
function reference(model){
  if(!model?.peaks){el('split').textContent='可用历史不足。';return;}
  el('split').textContent='固定参考：截至 '+data.as_of.slice(0,10)+' UTC，近 90 天 '+model.n+' 场，后段从 '+model.split+' 开始。上方筛选不改变这组参考。';
  const status={supported:'通过',few_hits:'命中日期不足',sparse:'样本不足',no_lift:'未优于对照',no_crossover:'未超过原档'};
  const rate=(q,k='same')=>q&&q.n?q[k]+'/'+q.n:'—';
  el('peaks').innerHTML=table(['档位','候选价带','前段','后段','后段对照','检验'],goals.map(g=>{const p=model.peaks[g];return tr([g,p?'('+p.over.toFixed(2)+', '+p.cut.toFixed(2)+']':'—',rate(p?.train),rate(p?.test),rate(p?.control),status[p?.status]||'无候选']);}));
  el('links').innerHTML=table(['衔接','原档报价','下一档报价','后段下一档','后段对照','检验'],goals.slice(0,7).map((g,i)=>{
    const l=model.links[g],c=l?.candidate;
    return tr([g+' → '+goals[i+1],l?(l.side==='above'?'> ':'≤ ')+l.boundary.toFixed(2):'—',c?'≤ '+c.cut.toFixed(2):'—',rate(c?.test,'next'),rate(c?.control,'next'),!c?'无候选':model.peaks[g]?.status!=='supported'?'原峰值未通过':status[c.status]]);
  }));
}
async function init(){
  const res=await fetch('goal-curves.json',{cache:'no-cache'});if(!res.ok)throw Error('data');data=await res.json();
  const s=data.summary;
  el('scope').textContent='共 '+s.locks+' 条锁档，'+s.eligible+' 场具备赛前报价，'+s.settled+' 场已结算，'+s.missing+' 场待核实。按 90 分钟计，7 球及以上合为一档。';
  for(const g of [...new Set(data.matches.map(r=>r.league))].sort())el('league').add(new Option(g,g));
  for(const key of ['total','target'])goals.forEach((g,i)=>el(key).add(new Option(g+' 球',i)));
  el('target').value='4';el('content').hidden=false;
  el('excluded').innerHTML='<p>以下 '+data.excluded.length+' 场未纳入：</p>'+data.excluded.map(r=>'<p>'+esc(title(r))+' · '+(r.reason==='after_kickoff'?'开赛后才锁档':'缺有效报价或时间')+'</p>').join('');
  const first=data.matches.find(r=>r.id===location.hash.slice(1))||data.matches.find(r=>r.home_team==='摩纳哥'&&r.score==='6-0');
  reference(data.latest);update(first?.id);
  el('prev').onclick=()=>show(el('match').selectedIndex-1);el('next').onclick=()=>show(el('match').selectedIndex+1);
  el('match').onchange=()=>show(el('match').selectedIndex);el('target').onchange=ladder;
  for(const id of ['league','total','kind','search'])el(id).oninput=()=>update();
  el('reset').onclick=()=>{for(const id of ['league','total','kind','search'])el(id).value='';el('target').value='4';update(first?.id);};
  el('list').onclick=e=>{const i=e.target.closest('button')?.dataset.index;if(i!=null){show(+i);el('match').focus();el('match').scrollIntoView({block:'center'});}};
  let timeout;window.addEventListener('resize',()=>{clearTimeout(timeout);timeout=setTimeout(()=>{show(el('match').selectedIndex);allocation();ladder();},150);});
}
init().catch(()=>{el('scope').textContent='数据未能加载，请刷新页面或下载逐场数据。';});
