"""Build a self-contained, offline case viewer from the verified dialogue replay."""
import argparse
import json
from pathlib import Path

from focus_check import query
from focus_data import lines

PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>工单里，哪一版出了问题？ · Ling</title>
<style>
:root{--ink:#142a3d;--muted:#4f6371;--accent:#125cca;--sea:#006c5e;--line:#d8e1e7;--bg:#f5f7f8;--err:#a43824}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.68 "Segoe UI","Microsoft YaHei",sans-serif}
main,.wide{width:min(1140px,94vw);margin:auto}header{background:#10283f;color:white;padding:20px 0}
.flex{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.space{justify-content:space-between}
.brand{font-size:20px;font-weight:700;letter-spacing:.02em}.brand small{font-size:13px;font-weight:400;color:#b6d7f1;margin-left:10px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(26px,3vw,35px);letter-spacing:-.025em}h2{font-size:17px}h3{font-size:14px;color:var(--muted)}
.intro{padding:26px 0 21px}p,small,label{color:var(--muted)}small{font-size:13px}
button,select,input{color:inherit;font:inherit;border:1px solid #bbcbd5;border-radius:7px;background:white;padding:7px 10px;min-width:0}
button,select{cursor:pointer}button:hover:not(:disabled){background:#eff5ff;color:var(--accent)}button:disabled{opacity:.42;cursor:default}
select{margin-left:5px}input{width:190px;max-width:100%}a{color:var(--accent);text-underline-offset:4px}a:hover{color:var(--sea)}
.stats,.turns{display:grid;gap:14px;grid-template-columns:1fr 1fr 1fr}.card{padding:18px 22px;border:1px solid var(--line);background:white;border-radius:12px}
.big{font:600 34px/1.45 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}.bar{background:#e6edf2;margin:7px 0;border-radius:4px;height:7px;overflow:hidden}
.bar i{display:block;height:100%;background:currentColor}#tuned{color:var(--sea)}#control{color:var(--accent)}#net{color:#263c56}
.filters{margin:18px 0 10px}.review{padding:0;overflow:hidden}.casehead{background:#f9fbfc;padding:13px 20px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
#thread{font-weight:600;overflow-wrap:anywhere}.inside{padding:20px}.turns{grid-template-columns:1fr 1fr;margin-bottom:20px}
blockquote{margin:10px 0 4px;font-size:17px;line-height:1.85;overflow-wrap:anywhere;white-space:pre-wrap}
.version{background:#eaf0f6;padding:3px 8px;border-radius:5px;color:#203d56;font-weight:600}
.turn{padding:12px 15px 16px;border-left:3px solid #bbccda;background:#f6f9fa}.turn.positive{border-color:var(--sea);background:#f1f9f6}
table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:9px;border-bottom:1px solid var(--line)}th{font-weight:500;color:var(--muted)}
.ok{color:var(--sea)}.bad{color:var(--err)}.advice{margin-top:17px}.advice a{overflow-wrap:anywhere}
#page{font-variant-numeric:tabular-nums}.empty{padding:32px}footer{font-size:13px;padding:16px 0 33px;color:var(--muted)}
@media(max-width:780px){.stats{grid-template-columns:1fr 1fr;gap:8px}.stats .card{padding:10px}#net{grid-column:1/-1}.turns{grid-template-columns:1fr}
.inside{padding:12px}.casehead{padding:12px}.big{font-size:26px}.flex{gap:8px}.filters{justify-content:start}td,th{padding:6px}table{font-size:14px}}
@media(max-width:520px){header{padding:12px 0}.brand small{font-size:12px;margin-left:2px}header span{font-size:12px}.intro{padding:15px 0}select,input{font-size:14px;padding:6px}
.intro label,.filters label{display:flex;align-items:center;justify-content:space-between;width:100%}.intro .flex,.filters>.flex:first-child,input{width:100%}
select{width:69%}.filters>.flex:last-child{justify-content:space-between;width:100%}td,th{font-size:13px;padding:4px}blockquote{font-size:16px}
.stats h3{font-size:13px;line-height:1.5}.stats>div:not(#net) h3{min-height:3em}}
</style></head>
<body><header><div class="wide flex space"><div class="brand">Ling <small>3.0-tiny / 检索查询改写</small></div><span>公开工单 · 离线复核</span></div></header>
<main><section class="intro flex space"><div><h1>工单里，哪一版出了问题？</h1><p id="intro"></p></div>
<div class="flex"><label>指标<select id="metric"><option value="0">整单选版</option><option value="5">选对且前五找回</option><option value="1">选对且首条找回</option></select></label>
<label>对照<select id="method"><option value="native">原生 Ling 双问</option><option value="direct">原生 Ling 第一问</option>
<option value="inverse">原生 Ling 第二问</option><option value="calibrated">只校准原生分数</option><option value="rule">故障词规则</option>
<option value="svm">字符 SVM</option><option value="hybrid">规则与 SVM</option></select></label>
<label>依据<select id="truth"><option value="gold">初始标注</option><option value="blind">三位 AI 盲评多数票</option></select></label></div></section>
<section class="stats">
<div class="card" id="tuned"><h3 id="tName">输出层微调 · 整单正确</h3><div class="big" id="tRate"></div><div class="bar"><i id="tBar"></i></div><small id="tCount"></small></div>
<div class="card" id="control"><h3 id="cName"></h3><div class="big" id="cRate"></div><div class="bar"><i id="cBar"></i></div><small id="cCount"></small></div>
<div class="card" id="net"><h3>同一批工单 · 净多答对</h3><div class="big" id="nRate"></div><small id="nCount"></small></div>
</section>
<section class="flex space filters"><div class="flex">
<label>看哪些工单<select id="slice"><option value="all">所有工单</option><option value="10">仅第一条故障</option>
<option value="01">仅第二条故障</option><option value="11">两条都有故障</option><option value="00">都没有明确证据</option>
<option value="adj">相邻评论</option><option value="single">仅一条故障</option><option value="prior">原抽样部分</option><option value="extra">原抽样以外</option><option value="diff">标注有分歧</option></select></label>
<label>逐例筛选<select id="filter"><option value="all">所有结果</option><option value="win">只有微调对</option>
<option value="loss">只有对照对</option><option value="fail">两者都错</option><option value="right">两者都对</option></select></label>
<input type="search" id="search" placeholder="编号、仓库或原文" aria-label="搜索编号仓库或原文"></div>
<div class="flex"><button id="prev">上一单</button><span id="page" aria-live="polite"></span><button id="next">下一单</button></div></section>
<article class="card review"><div class="empty" id="empty" hidden>没有匹配的工单。请调整筛选范围。</div><div id="detail">
<div class="casehead flex space"><span id="thread"></span><small id="gap"></small></div>
<div class="inside"><div class="turns" id="turns"></div>
<table><thead><tr><th>判断依据</th><th>第一条</th><th>第二条</th><th>整单</th></tr></thead><tbody id="results"></tbody></table>
<div class="advice"><h2>微调模型建议的检索</h2><div id="queries"></div><p id="reason"></p></div></div></div></article>
<footer>上方统计随工单范围和标注依据更新，逐例筛选和文字搜索仅改变下方列表。每条评论各有一个版本号，全部选对才计一单。原文已去除部分格式和链接，评论可能来自不同作者。工单中提到的版本可能是运行环境。检索前请核对组件与原文。离线页面读取已保存的分数，只在点击链接时打开 GitHub。</footer>
</main><script id="dataset" type="application/json">__DATA__</script>
<script>
'use strict';
const rows=JSON.parse(document.getElementById('dataset').textContent);
const $=id=>document.getElementById(id);
const set=(id,value)=>{$(id).textContent=value};
const add=(parent,tag,value,cls='')=>{const e=document.createElement(tag);e.textContent=value;e.className=cls;parent.append(e);return e};
const link=(parent,t,url)=>{const a=add(parent,'a',t);a.href=url;a.target='_blank';a.rel='noreferrer noopener';return a};
const describe=v=>v==='1'?'有报告':'无明确报告';
const method=()=>$('method').value, label=()=>$('truth').value;
const limit=()=>Number($('metric').value);
const reachable=r=>!limit()||[0,1].every(i=>r[label()][i]==='0'||(r.ranks[i]>0&&r.ranks[i]<=limit()));
const pass=(r,m)=>r.choices[m]===r[label()]&&reachable(r);
const result=r=>pass(r,'tuned')?(pass(r,method())?'right':'win'):(pass(r,method())?'loss':'fail');
const name=()=>$('method').selectedOptions[0].textContent;
let items=[],index=0;
function show(){
 const r=items[index];
 set('page',r?(index+1)+' / '+items.length:'0 / 0');
 $('prev').disabled=!r||!index;$('next').disabled=!r||index===items.length-1;
 $('empty').hidden=!!r;$('detail').hidden=!r;
 if(!r)return;
 set('thread',r.id+'  ·  '+r.repo+' #'+r.source[0].split('#')[0].split('/').pop());
 set('gap',(r.gap===1?'相邻评论':'中间隔了 '+(r.gap-1)+' 条评论')+'  ·  '+(r.unanimous?'三位盲评一致':'盲评有分歧'));
 const t=$('turns'),q=$('queries'),body=$('results'); t.replaceChildren();body.replaceChildren();q.replaceChildren();
 for(let i=0;i<2;i++){
   const panel=add(t,'section','','turn'+(r[label()][i]==='1'?' positive':''));
   const h=add(panel,'div','','flex space');
   add(h,'span',(i?'后':'先')+'  ·  '+r.versions[i],'version');link(h,'查看原评论 ↗',r.source[i]);add(panel,'blockquote',r.turns[i]);
   const snap=add(panel,'div','','flex space');
   add(snap,'small',r.ranks[i]?'快照中原帖排第 '+r.ranks[i]+' 位':'快照前五条未见原帖');
   link(snap,'实时检索 ↗',r.queries[i].url);
   if(r.choices.tuned[i]==='1')link(add(q,'div',''),r.queries[i].query+' ↗',r.queries[i].url);
 }
 if(!q.childElementCount)add(q,'p','先请用户说明复现版本和具体症状。');
 set('reason',!reachable(r)?'即使选对全部版本，本单仍无法在指定范围内找回原帖。':'找回原帖只说明检索可达。同一帖子可以包含正常版本和故障版本。');
 for(const [title,bits,model] of [['输出层微调',r.choices.tuned,true],[name(),r.choices[method()],true],['初始标注',r.gold,false],['盲评多数票',r.blind,false]]){
   const tr=add(body,'tr','');add(tr,'td',title);
   for(let j=0;j<2;j++)add(tr,'td',describe(bits[j]),bits[j]===r[label()][j]?'':'bad');
   const correct=bits===r[label()]&&(!model||reachable(r));
   add(tr,'td',model?(correct?'通过':(bits===r[label()]?'未找回':'选版错')):(correct?'一致':'分歧'),correct?'ok':'bad');
 }
}
function refresh(){
 const s=$('slice').value,f=$('filter').value,t=$('search').value.trim().toLowerCase();
 const group=rows.filter(r=>(!limit()||r[label()]!=='00')&&(s==='all'||s===r[label()]||
   (s==='adj'&&r.gap===1)||(s==='prior'&&r.prior)||(s==='extra'&&!r.prior)||
   (s==='single'&&['01','10'].includes(r[label()]))||(s==='diff'&&(r.blind!==r.gold||!r.unanimous))));
 const c=k=>group.filter(r=>result(r)===k).length;
 const a=c('win'),b=c('loss'),d=c('right'),n=group.length;
 const title=limit()?' · 选对且找回':' · 整单正确';
 set('tName','输出层微调'+title);set('cName',name()+title);
 set('intro',limit()?'只计有故障报告的 '+n+' 单。全部选对时，最多找回 '+group.filter(reachable).length+' 单。':
   n+' 单，来自 '+new Set(group.map(r=>r.repo)).size+' 个未参与训练的仓库。两条都判对才得分。');
 for(const [key,num] of [['t',a+d],['c',b+d]]){
   const pct=n?(100*num/n).toFixed(1)+'%':'0%';
   set(key+'Rate',n?pct:'—');set(key+'Count',num+' / '+n+' 单');$(key+'Bar').style.width=pct;
 }
 set('nRate',(a>b?'+':'')+(a-b)+' 单');
 set('nCount','微调独对 '+a+' · 对照独对 '+b+' · 都错 '+c('fail'));
 items=group.filter(r=>(f==='all'||result(r)===f)&&[r.id,r.repo,...r.turns].join(' ').toLowerCase().includes(t));
 index=0;show();
}
for(const id of ['truth','method','filter','slice','metric'])$(id).onchange=refresh;
$('search').oninput=refresh;$('prev').onclick=()=>{if(index>0){index--;show()}};
$('next').onclick=()=>{if(index+1<items.length){index++;show()}};
refresh();
</script></body></html>'''


def render(rows):
    compact = []
    for r in rows:
        view = {k:r[k] for k in ('id','turns','repo','source','gap','versions','choices','gold','blind','unanimous','ranks','prior')}
        view['queries'] = [query(r['repo'],v) for v in r['versions']]
        compact.append(view)
    data = json.dumps(compact, ensure_ascii=False, separators=(',',':')).replace('<',r'\u003c')
    return PAGE.replace('__DATA__',data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('replay/cases.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('工单复核.html'))
    args = parser.parse_args()
    args.output.write_bytes((render(lines(args.input))+'\n').encode())
