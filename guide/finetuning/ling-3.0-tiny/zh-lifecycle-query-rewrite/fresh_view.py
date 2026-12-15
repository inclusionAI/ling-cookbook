"""Generate a self-contained viewer for the new repositories only, with no network requests."""
import argparse
from pathlib import Path
import json
from dialogue_report import PAGE
from focus_check import query
from focus_data import lines

# Reuse the typography and per-turn layout of the original release.
STYLE = PAGE.split('<style>',1)[1].split('</style>',1)[0]
HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>Ling · 新仓库独立复测</title>
<style>__STYLE__
h1{font-size:clamp(23px,3vw,32px)}.intro{padding:21px 0 12px}.choices{padding:10px 0 18px}
.choices label{display:flex;align-items:center;justify-content:space-between;gap:4px}
.flex button{white-space:nowrap}.good{color:var(--sea)}.risk{color:var(--err)}
.filters{margin:15px 0}.muted{font-size:13px;color:#516c79}.inside{padding-top:15px}
#delta{margin:12px 0 0;line-height:1.7}#meaning{margin-top:12px}.turn{overflow-wrap:anywhere}
@media(max-width:780px){.choices label{width:100%}.choices select{width:68%} .stats{grid-template-columns:1fr 1fr}.stats h3{min-height:auto!important}}
</style></head><body>
<header><div class="wide flex space"><div class="brand">Ling <small>3.0-tiny · 中文工单检索</small></div><span>独立复测 · 2026-12-15</span></div></header>
<main><section class="intro"><h1>减少漏报，要多查多少版本？</h1><p id="lead"></p></section>
<section class="flex choices">
<label>微调策略<select id="policy"><option value="tuned">新输出层 · 默认</option><option value="tuned90">新输出层 · 优先召回</option><option value="previous">上版输出层</option></select></label>
<label>对照<select id="baseline"><option value="hybrid">规则加字符 SVM</option><option value="hybrid90">规则加 SVM · 优先召回</option>
<option value="rule">纯规则</option><option value="svm">字符 SVM</option><option value="native">原生 Ling 双问</option><option value="direct">原生 Ling 单条</option>
<option value="inverse">原生 Ling 上下文</option><option value="calibrated">仅校准原生分数</option><option value="previous">上版输出层</option><option value="tuned">新输出层 · 默认</option></select></label>
<label>工单范围<select id="slice"><option value="all">全部新仓库</option><option value="fresh">本次检索新增</option><option value="candidate">此前未评分候选</option>
<option value="unanimous">三票一致</option><option value="adjacent">相邻评论</option><option value="longer">超过上轮长度</option><option value="00">应澄清</option>
<option value="10">仅第一条报告</option><option value="01">仅第二条报告</option><option value="11">两条都有报告</option></select></label>
</section>
<section class="stats">
<div id="tuned" class="card"><h3 id="title1"></h3><div id="exact1" class="big"></div><div class="bar"><i id="bar1"></i></div><small id="action1"></small></div>
<div id="control" class="card"><h3 id="title2"></h3><div id="exact2" class="big"></div><div class="bar"><i id="bar2"></i></div><small id="action2"></small></div>
<div class="card" id="net"><h3>整单正确数差值</h3><div class="big" id="gain"></div><small id="pairs"></small></div>
</section>
<div id="delta"></div><p class="muted">两条评论分别决定是否检索，每单要全对。召回优先的阈值在训练集按仓库交叉验证中确定。这里比较建议检索的版本，未计算网页排名。</p>
<section class="filters flex space"><div class="flex"><select aria-label="结果" id="filter"><option value="all">全部案例</option><option value="win">仅左侧正确</option><option value="loss">仅对照正确</option><option value="both">共同正确</option><option value="fail">共同错误</option><option value="miss">左侧漏报</option><option value="extra">左侧误选</option></select>
<input type="search" id="find" placeholder="编号、仓库或文字" aria-label="搜索内容"></div>
<div class="flex"><button id="prev">上一单</button><span id="page"></span><button id="next">下一单</button></div></section>
<article class="card review"><div class="empty" id="empty" hidden>没有匹配的工单。</div><div id="detail">
<div class="casehead flex space"><strong id="thread"></strong><small id="status"></small></div>
<div class="inside"><div class="turns" id="turns"></div>
<table><thead><tr><th>方法</th><th>先发言</th><th>后发言</th><th>整单</th></tr></thead><tbody id="scores"></tbody></table>
<div id="meaning"></div><div id="links"></div></div></div></article>
<footer>底色标出多数票认为存在故障报告的版本。三位评审均为 AI，可能犯相同的错误。每条评论只含一个点分版本，可能来自不同作者或组件。所有统计来自保存的预测。只有点击来源或查询时才打开 GitHub。案例筛选不改变上方整组统计。</footer>
</main><script type="application/json" id="data">__ROWS__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),set=(id,t)=>{$(id).textContent=t};
const data=JSON.parse($('data').textContent),a=()=>$('policy').value,b=()=>$('baseline').value;
const title=id=>$(id).selectedOptions[0].textContent;
const add=(p,k,t,c='')=>{const e=document.createElement(k);e.textContent=t;e.className=c;p.append(e);return e};
const link=(p,t,u)=>{const e=add(p,'a',t);e.href=u;e.target='_blank';e.rel='noreferrer noopener'};
const status=r=>r.choices[a()]===r.gold?(r.choices[b()]===r.gold?'both':'win'):(r.choices[b()]===r.gold?'loss':'fail');
const wrong=(r,k,g)=>[0,1].filter(j=>r.gold[j]===g&&r.choices[k][j]!==g).length;
let items=[],index=0;
function show(){
 const r=items[index];set('page',r?(index+1)+' / '+items.length:'0 / 0');
 $('prev').disabled=!r||index===0;$('next').disabled=!r||index===items.length-1;
 $('empty').hidden=!!r;$('detail').hidden=!r;if(!r)return;
 set('thread',r.id+' · '+r.repo+' #'+r.source[0].split('#')[0].split('/').pop());
 set('status',(r.gap===1?'相邻评论':'中间隔 '+(r.gap-1)+' 条')+' · '+(r.unanimous?'三票一致':'盲评分歧'));
 for(const id of ['turns','scores','links'])$(id).replaceChildren();
 for(let j=0;j<2;j++){
  const panel=add($('turns'),'section','','turn'+(r.gold[j]==='1'?' positive':''));
  const header=add(panel,'div','','flex space');add(header,'span',(j?'后':'先')+' · '+r.versions[j],'version');
  link(header,'原文 ↗',r.source[j]);add(panel,'blockquote',r.turns[j]);
  if(r.choices[a()][j]==='1')link(add($('links'),'div',''),r.queries[j].query+' ↗',r.queries[j].url);
 }
 set('meaning',r.choices[a()]==='00'?'左侧建议先询问具体复现版本和症状。':'左侧建议分别核实下列版本及其所属组件。');
 for(const [label,bits] of [[title('policy'),r.choices[a()]],[title('baseline'),r.choices[b()]],['AI 多数票',r.gold]]){
  const tr=add($('scores'),'tr','');add(tr,'td',label);
  for(let j=0;j<2;j++)add(tr,'td',bits[j]==='1'?'检索':'略过',bits[j]!==r.gold[j]?'bad':'');
  add(tr,'td',label==='AI 多数票'?'参考':bits===r.gold?'正确':'错误',bits===r.gold?'good':'bad');
 }
}
function refresh(){
 const s=$('slice').value,f=$('filter').value,t=$('find').value.trim().toLowerCase();
 const group=data.filter(r=>s==='all'||r.pool===s||r.gold===s||(s==='unanimous'&&r.unanimous)||(s==='adjacent'&&r.gap===1)||(s==='longer'&&r.longer));
 const counts=k=>group.filter(r=>status(r)===k).length,n=group.length,w=counts('win'),l=counts('loss');
 const signed=x=>x>0?'+'+x:String(x);
 const metrics=[a(),b()].map((k,i)=>{
  const ok=group.filter(r=>r.choices[k]===r.gold).length;
  const fail=x=>group.reduce((sum,r)=>sum+wrong(r,k,x),0),miss=fail('1'),extra=fail('0');
  const pct=n?(100*ok/n).toFixed(1):0;
  set('title'+(i+1),title(i?'baseline':'policy'));set('exact'+(i+1),n?pct+'%':'—');$('bar'+(i+1)).style.width=pct+'%';
  set('action'+(i+1),ok+'/'+n+' 单 · 误选 '+extra+' 版 · 漏报 '+miss+' 版');return {miss,extra}
 });
 set('gain',signed(w-l)+' 单');set('pairs','左侧独对 '+w+' · 对照独对 '+l+' · 都错 '+counts('fail'));
 set('delta','左侧相对对照的版本数变化　漏报 '+signed(metrics[0].miss-metrics[1].miss)+'　误选 '+signed(metrics[0].extra-metrics[1].extra));
 items=group.filter(r=>(f==='all'||status(r)===f||(f==='miss'&&wrong(r,a(),'1'))||(f==='extra'&&wrong(r,a(),'0')))&&[r.id,r.repo,...r.turns].join(' ').toLowerCase().includes(t));
 index=0;show();
}
set('lead',data.length+' 个新仓库，每个仓库取一单。切换微调策略和对照，可逐条查看模型修正或新增的错误。');
for(const k of ['policy','baseline','filter','slice'])$(k).onchange=refresh;
$('find').oninput=refresh;$('prev').onclick=()=>{if(index){index--;show()}};$('next').onclick=()=>{if(index+1<items.length){index++;show()}};refresh();
</script></body></html>'''


def render(rows):
    values=[dict(**r,queries=[query(r['repo'],v) for v in r['versions']]) for r in rows]
    return HTML.replace('__STYLE__',STYLE).replace('__ROWS__',json.dumps(
        values,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('fresh-replay/cases.jsonl'))
    p.add_argument('--output',type=Path,default=Path('新工单复核.html'))
    args=p.parse_args()
    args.output.write_bytes((render(lines(args.input))+'\n').encode())
