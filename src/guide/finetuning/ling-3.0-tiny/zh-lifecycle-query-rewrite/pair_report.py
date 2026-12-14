"""Build a standalone, offline comparison from the checked paired predictions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluate import read_json, read_jsonl
from verify_pairs import PACKET, indexed, replay


def payload():
    summary, results = replay()
    projects = read_json(PACKET / 'manifest.json')['projects']
    inputs = indexed(PACKET / 'inputs.jsonl')
    docs = {row['doc_id']: row['text'] for row in read_jsonl(PACKET / 'corpus.jsonl')}
    pairs = defaultdict(list)
    for row in results:
        pairs[row['pair']].append({**row, 'history': inputs[row['id']]['history']})
    return {'scores': summary['all'], 'pairs': list(pairs.values()), 'docs': docs, 'projects': projects}


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>只换版本，不换问题 · 多轮检索实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:#172d2b;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{width:min(1120px,94%);margin:32px auto 42px}header,nav,.bar,.sources{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar,.sources{justify-content:space-between}header{border-bottom:1px solid #cdd9d3;padding-bottom:18px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,34px);letter-spacing:-.02em;margin:4px 0}h2{font-size:clamp(18px,2.2vw,24px);margin:8px 0 18px}
small,.muted,footer{font-size:13px;color:#526967}header small,strong,a{color:#006b5c}header small{letter-spacing:.08em;font-weight:700}
button,select{font:inherit;color:inherit;background:#fff;border:1px solid #cbd7d3;border-radius:9px;cursor:pointer;padding:8px 12px;min-height:42px}
button:hover,select:hover{border-color:#147361}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #d99031}
#methods{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:18px 0}#methods button{text-align:left;padding:13px 15px}
#methods span{display:block;font-weight:600;font-size:14px}#methods b{font:600 25px/1.65 ui-monospace,Consolas,monospace}
#methods button[aria-pressed=true]{background:#09594e;color:white;border-color:#09594e}#methods button[aria-pressed=true] small{color:#d1ede5}
nav{margin:0 0 22px;gap:8px}nav select{min-width:0;max-width:100%}#pair{flex:1}#position{min-width:65px;text-align:center;font-variant-numeric:tabular-nums}
article{background:white;padding:22px;border:1px solid #d2ddd7;border-radius:14px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.side{min-width:0}.side+div{padding-left:24px;border-left:1px solid #dce5df}.context{background:#f3f5f1;border-radius:8px;padding:12px 14px;margin:10px 0 6px}
mark{color:#005c54;font-weight:700;background:#d8eee6;border-radius:3px;padding:1px 3px}.context p+p{margin-top:6px}
summary{cursor:pointer;color:#496b64;font-size:13px}details{margin:6px 0 12px}details p{font-size:14px;margin-top:6px;overflow-wrap:anywhere}
.result{padding:13px 15px;background:#e9f5ef;border-left:3px solid #20836a;border-radius:3px 8px 8px 3px}.bad{background:#fff2e8;border-color:#b6521e}.bad strong{color:#9d4516}
.query{overflow-wrap:anywhere;padding-bottom:12px;min-height:66px}.target{margin:12px 0 4px;overflow-wrap:anywhere}.result p{margin-top:3px;overflow-wrap:anywhere}
.sources{border-top:1px solid #dce5df;padding-top:14px;margin-top:18px}a{font-size:13px;text-underline-offset:3px}footer{margin:14px 0}
@media(max-width:810px){#methods{grid-template-columns:repeat(3,minmax(0,1fr))}.columns{grid-template-columns:1fr}.side+div{border:0;border-top:1px solid #dce5df;padding:18px 0 0}.query{min-height:0}#pair{flex-basis:46%}}
@media(max-width:560px){main{margin:18px auto}article{padding:14px}#methods{grid-template-columns:1fr 1fr;gap:6px}#methods button{padding:9px 10px}#methods button:last-child{grid-column:1/-1}#methods b{font-size:20px}#methods span{font-size:13px}#methods small{font-size:12px}#filter,#pair{flex-basis:100%;width:100%}nav{justify-content:center}.bar{gap:4px}}
</style></head><body><main>
<header><div><small>LING-3.0-TINY　/　中文多轮检索</small><h1>只换版本，不换问题</h1>
<p class="muted">同一句追问，两段历史。只有两边都把目标排在第一，才算整对命中。</p></div>
<strong>24 个项目　·　96 对　·　1,036 条文档</strong></header>
<div id="methods" role="group" aria-label="切换检索方法，显示整体 nDCG 和整对首位命中"></div>
<nav aria-label="选择样例"><select id="filter" aria-label="筛选"><option value="all">全部样例</option><option value="indirect">间接指代</option>
<option value="miss">纯 v1 未整对命中</option><option value="help">版本规则改善</option><option value="harm">版本规则误伤</option></select>
<select id="pair" aria-label="切换问题"></select><button id="prev">← 上一对</button><span id="position"></span><button id="next">下一对 →</button></nav>
<article id="detail" aria-live="polite"></article>
<footer>点击上方方法比较同一对历史。方法卡片为全量 nDCG@10 与整对首位命中，不随筛选改变。历史拼接采用词项集合，交换版本不会改变它的排名。<br>
这是构造对话和已保存的真实模型输出，不是在线推理。日期对应固定版本表，不代表当前维护承诺。规则收益的项目重采样区间跨零。</footer>
</main><script type="application/json" id="payload">__DATA__</script><script>
const get = name => document.getElementById(name);
const data = JSON.parse(get('payload').textContent);
const names = {history_user:'拼接用户历史',base:'基座改写',v1:'微调 v1',history_user_anchor:'拼接历史 + 版本规则',v1_anchor:'微调 v1 + 版本规则'};
const escapeText = text => String(text).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
let method = 'v1', selection = [], index = 0;
const filters = {all:()=>true,indirect:pair=>!pair[0].explicit,miss:pair=>pair.some(row=>row.scores.v1<1),
  help:pair=>pair.some(row=>row.scores.v1_anchor>row.scores.v1),harm:pair=>pair.some(row=>row.scores.v1_anchor<row.scores.v1)};
function panel(row) {
  const hits = row.ranked[method], position = hits.indexOf(row.target)+1, correct = position===1;
  const arm = method.replace('_anchor',''), query = row.queries[arm];
  const highlight = value => escapeText(value).replace(/(\d+(?:\.\d+)*)。/g,'<mark>$1</mark>。');
  const history = row.history.map(turn=>`<p>${turn.role==='user'?'用户':'助手'}：${escapeText(turn.content)}</p>`).join('');
  const signal = method.endsWith('_anchor') ? (row.anchor?'优先版本：'+escapeText(row.anchor.join(' ')):'无唯一版本，沿用原排序') : '';
  return `<div class="side"><div class="bar"><b>历史 ${row.side?'B':'A'}</b><small>${row.id}　${signal}</small></div>
  <div class="context"><p>${highlight(row.history[0].content)}</p><p>${highlight(row.history[2].content)}</p></div>
  <details><summary>查看全部六条消息</summary>${history}</details>
  <div class="query"><small>${names[method]} · 检索文本</small><p>${escapeText(query || '（模型输出为空）')}</p></div>
  <div class="result ${correct?'':'bad'}"><div class="bar"><strong>${correct?'首位命中':position?'目标排第 '+position+' 位':'目标未进前十'}</strong>
  <small>nDCG　${row.scores[method].toFixed(4)}</small></div><p>${escapeText(data.docs[hits[0]]||'没有候选文档')}</p></div>
  <p class="target"><small>目标文档　</small>${escapeText(data.docs[row.target])}</p>
  <details><summary>检查前十名次</summary>${hits.map((ident,rank)=>`<p>${rank+1}. ${ident===row.target?'✓ ':''}${escapeText(data.docs[ident])}</p>`).join('')||'无候选'}</details></div>`;
}
function render() {
  const pair = selection[index], first = pair[0], project = data.projects[first.group];
  get('position').textContent = `${index+1} / ${selection.length}`;
  get('pair').selectedIndex = index;
  for (const button of get('methods').children) button.setAttribute('aria-pressed',button.value===method);
  const status = pair.every(row=>row.scores[method]===1)?'两侧首位均命中':'未整对命中';
  get('detail').innerHTML = `<div class="bar"><small>${escapeText(project.project)}　/　${first.explicit?'复述位置名称':'间接指代'}　/　相同末问</small>
    <b>${names[method]}　·　${status}</b></div><h2>${escapeText(first.queries.raw)}</h2>
    <div class="columns">${pair.map(panel).join('')}</div><div class="sources"><small>依据：endoflife.date · 固定 Git 快照</small>
    <a href="${escapeText(project.snapshot)}" target="_blank" rel="noopener noreferrer">核对版本记录 ↗</a>
    <a href="${escapeText(project.policy)}" target="_blank" rel="noopener noreferrer">上游维护政策 ↗</a></div>`;
}
function filterPairs() {
  selection = data.pairs.filter(filters[get('filter').value]); index = 0;
  get('pair').replaceChildren(...selection.map(pair=>new Option(data.projects[pair[0].group].project+' · '+pair[0].queries.raw)));
  render();
}
for (const [key,title] of Object.entries(names)) {
  const scores = data.scores.methods[key], button = document.createElement('button');
  button.value = key;
  button.innerHTML = `<span>${title}</span><b>${scores.ndcg10.toFixed(4)}</b> <small>nDCG</small><br><small>整对首位　${scores.both_top1} / ${data.scores.pairs}</small>`;
  button.onclick = () => {method=key;render()}; get('methods').append(button);
}
get('filter').onchange = filterPairs;
get('pair').onchange = () => {index=get('pair').selectedIndex;render()};
get('prev').onclick = () => {index=(index+selection.length-1)%selection.length;render()};
get('next').onclick = () => {index=(index+1)%selection.length;render()};
filterPairs();
</script></body></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('pairs.html'))
    args = parser.parse_args()
    raw = json.dumps(payload(), ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    args.output.write_text(PAGE.replace('__DATA__', raw), encoding='utf-8', newline='\n')
