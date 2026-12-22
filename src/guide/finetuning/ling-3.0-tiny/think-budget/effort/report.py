"""Build a portable, offline Chinese dashboard from the published metrics."""

import argparse
import json
from pathlib import Path

HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ThinkBudget · 推理预算实验</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172f36;background:#f3f6f5;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1090px;margin:auto;padding:32px 24px}p{margin:4px 0 14px;color:#49626a}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em;margin:5px 0}h2{font-size:19px;margin:0 0 8px}
header b{color:#006a60;letter-spacing:.12em;font:700 14px monospace}
.controls,.stats,.legend{display:flex;gap:14px;flex-wrap:wrap}
label{flex:1;font-size:13px;font-weight:600;min-width:164px}
select{font:inherit;font-size:15px;background:white;border:1px solid #abc0c1;border-radius:8px;padding:10px;width:100%;color:#173c43;margin-top:5px}
section,.stat{border:1px solid #dfe8e6;border-radius:14px;background:white;margin-top:18px;padding:22px}
.stat{flex:1;min-width:150px;color:#406068;padding:16px 20px}.stat strong{display:block;color:#0d514b;font:650 32px/1.35 system-ui;font-variant-numeric:tabular-nums}
#bar{height:22px;display:flex;border-radius:5px;overflow:hidden;margin:14px 0}.legend{justify-content:space-between;font-variant-numeric:tabular-nums}
i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:7px}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;border-bottom:1px solid #e5ecea}th{color:#537178;font-size:13px}
td:first-child,th:first-child{text-align:left}tr.top{background:#e3f6ef;font-weight:bold}
.scroll{overflow:auto}footer,small{color:#546d75;font-size:13px}footer{margin:18px 0}
@media(max-width:620px){main{padding:18px 12px}section,.stat{padding:14px}.stats{gap:6px}.stat{min-width:125px}.stat strong{font-size:25px}.legend{gap:8px;font-size:13px}td,th{padding:8px}}
</style>
<main>
<header><b>THINKBUDGET / 02</b><h1>一道题，值得多想多久？</h1>
<p>Ling-3.0-tiny 给题目分配推理预算，Qwen3.8-27B 解题。这里回放 512 道 GSM8K 留出题的真实结果，所有数据都保存在本页。</p></header>
<div class="controls">
<label>策略范围<select id="mode"><option value="native">原生思考四档</option><option value="extended">四档 + 紧凑列式</option></select></label>
<label>分配方式<select id="rule"><option value="price">单题按效用选择</option><option value="budget">批量按平均预算分配</option></select></label>
<label id="valueLabel"><span id="caption"></span><select id="value"></select></label>
<label>Ling 运行方式<select id="batch"><option value="selected">每批 16 题</option><option value="serving">逐题推理</option></select></label>
</div>
<div class="stats" aria-live="polite"><div class="stat">答对题数<strong id="n"></strong></div><div class="stat">正确率<strong id="acc"></strong></div><div class="stat">平均输出 token<strong id="cost"></strong></div><div class="stat">其中思考 token<strong id="think"></strong></div></div>
<section><h2>策略分配</h2><div id="bar"></div><div class="legend" id="legend"></div><p id="explain" style="margin:16px 0 0"></p></section>
<section><h2>同一批题上的对照</h2><div class="scroll"><table><thead><tr><th>策略</th><th>答对</th><th>正确率</th><th>平均输出</th><th>其中思考</th><th>截断率</th></tr></thead><tbody id="table"></tbody></table></div>
<p id="note" style="margin:12px 0 0"></p></section>
<footer>四档的输出上限均为 1,536 token。紧凑列式关闭思考，改用单独指令和 96 token 上限。思考长度含结束标记，未结束思考按错误计。统计不含 Ling 的前向计算与 Qwen 的输入开销，无法直接换算为耗时或账单。每题每种策略各运行一次。</footer>
</main>
<script>
const M=__METRICS__, $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(2)+'%';
const arms=['off','low','medium','xhigh','compact'], names=['关闭','低','中','极高','紧凑列式'], colors=['#768690','#007f73','#6297d1','#9468be','#da9643'];
function populate(){
 const budget=$('rule').value==='budget';
 $('caption').textContent=budget?'目标均值（token）':'每 100 token 的效用代价';
 const vals=Object.keys(budget?M.native_budgets:M.native);
 $('value').replaceChildren(...vals.map(v=>new Option(budget?v:Number(v).toFixed(3),v)));
 $('value').value=budget?'96':'0.05';render()
}
function render(){
 const mode=$('mode').value, budget=$('rule').value==='budget',v=$('value').value, live=$('batch').value==='serving';
 const entry=M[mode][budget?'0.05':v], base=entry.policies, B=budget?M[mode+'_budgets'][v]:null;
 const r=budget?B[$('batch').value]:base[live?'serving':M.deployment];
 for(const [id,val] of Object.entries({n:r.correct+' / '+M.test,acc:pct(r.ok),cost:r.tokens.toFixed(2),think:r.thinking_tokens.toFixed(2)})) $(id).textContent=val;
 const list=arms.slice(0,mode==='native'?4:5);
 $('bar').innerHTML=list.map((a,i)=>'<div style="width:'+100*r.counts[i]/M.test+'%;background:'+colors[i]+'"></div>').join('');
 $('legend').innerHTML=list.map((a,i)=>'<span><i style="background:'+colors[i]+'"></i>'+names[i]+' '+r.counts[i]+' 题</span>').join('');
 $('explain').textContent=budget?'目标 '+v+'，模型预计 '+r.predicted_tokens.toFixed(2)+'，实际 '+r.tokens.toFixed(2)+' token。预算约束作用于预测值，实际用量会有偏差。':'每多生成 100 token，需要预计答对概率提高 '+(100*Number(v)).toFixed(1)+' 个百分点。当前实测平均效用为 '+r.utility.toFixed(4)+'。';
 const choices=[['所选模型 · '+(live?'逐题':'批量'),r],['按题长分组',budget?B.length:base.length]];
 if(!budget) choices.push(['原生 Ling',base.raw]);
 ['head','shared','attention','joint'].forEach((key,i)=>choices.push([['仅预测头','共享专家 LoRA','注意力 LoRA','联合 LoRA'][i],budget?B[key]:base[key+'-1221']]));
 list.forEach((a,i)=>choices.push(['固定 · '+names[i],base[a]]));
 $('table').innerHTML=choices.map(([name,x],i)=>'<tr class="'+(i?'':'top')+'"><td>'+name+'</td><td>'+x.correct+'</td><td>'+pct(x.ok)+'</td><td>'+x.tokens.toFixed(2)+'</td><td>'+x.thinking_tokens.toFixed(2)+'</td><td>'+pct(x.capped)+'</td></tr>').join('');
 $('note').textContent=budget?'在所选模型的实际平均用量内，与题面无关的最佳固定策略随机混合正确率为 '+pct(r.fixed_mix_accuracy)+'。这是用测试集汇总值计算的事后参照。':'各微调对照使用相同随机种子 1221，每批 16 题。逐题与批量的策略选择有 '+entry.same_as_serving+' 题一致。';
}
$('rule').onchange=populate; for(const k of ['value','mode','batch']) $(k).onchange=render; populate();
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, default=Path("reference/metrics.json"))
    p.add_argument("--output", type=Path, default=Path("ThinkBudget.html"))
    a = p.parse_args()
    metrics = json.dumps(json.loads(a.metrics.read_text()), separators=(",", ":"), allow_nan=False)
    a.output.write_text(
        HTML.replace("__METRICS__", metrics.replace("<", r"\u003c")), encoding="utf8"
    )
