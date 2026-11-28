"""Build a self-contained HTML report from results/massive_stats.json.

Usage: python3 -I scripts/build_data_report.py DATA_DIR STATS_JSON OUT_HTML
"""

import json
import random
import sys
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MASSIVE data report</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#191919;--mute:#666;--line:#e4e4e0;--a:#257de0;--b:#f47230;--hl:#e3effc}
@media (prefers-color-scheme:dark){:root{--bg:#101010;--card:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#333;--a:#338ced;--b:#e76624;--hl:#12304f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:24px 16px}h1{margin:0 0 4px}h2{margin:36px 0 8px}h3{margin:0 0 8px;font-size:15px}
p{margin:6px 0}.mute{color:var(--mute)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:10px 0}
.grid{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.grid .card{margin:0}
.tiles{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}.tiles .card{margin:0}.tiles b{display:block;font-size:26px}
.row{display:grid;grid-template-columns:minmax(90px,200px) 1fr;gap:8px;align-items:center;padding:2px 0}.row>span{overflow-wrap:anywhere;font-size:13px}
.bar{display:flex;align-items:center;gap:6px;margin:1px 0}.bar i{height:10px;background:var(--a);border-radius:0 4px 4px 0;min-width:1px}.bar.b i{background:var(--b)}
.bar small{color:var(--mute);white-space:nowrap}.row:hover{background:var(--hl)}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--a);margin:0 4px 0 12px}.key.b{background:var(--b)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:start;vertical-align:top}
td.n,th.n{text-align:right}mark{background:var(--hl);color:inherit;border-radius:4px;padding:0 4px}mark sub{color:var(--mute);margin-inline-start:4px}
code,pre{font:12px/1.5 ui-monospace,monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:4px 0}
select,input,button{font:inherit;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px 10px;max-width:100%}
.filters{display:flex;gap:8px;flex-wrap:wrap}summary{cursor:pointer;color:var(--mute)}
</style></head><body><main>
<h1>MASSIVE: English and Arabic</h1>
<p class="mute">Voice-assistant commands and questions, text only. Version 1.1, computed from the downloaded files. CC BY 4.0, Amazon; English comes from SLURP (CC BY 4.0).</p>
<div class="tiles" id="tiles"></div>
<h2>What stands out</h2><div class="card"><ul id="findings"></ul></div>
<h2>Samples</h2>
<p class="mute">Random training pairs (seed 42), up to 8 per intent. Highlights are the tagged details (slots).</p>
<div class="filters"><select id="topic"></select><select id="intent"></select><input id="q" placeholder="Search text"><button id="more">Show more</button></div>
<div class="card scroll"><table><thead><tr><th>Intent</th><th>English</th><th>Arabic (ar-SA)</th></tr></thead><tbody id="samples"></tbody></table><p class="mute" id="count"></p></div>
<h3>Possible target format for the model</h3><div class="card"><pre id="target"></pre><p class="mute">An illustration built from the first sample. The format is not decided.</p></div>
<h2>Splits</h2><div class="card scroll"><table id="splits"></table></div>
<h2>Topics and intents</h2><p class="mute">Training split; counts are identical in both languages.</p>
<div class="grid"><div class="card"><h3>18 topics</h3><div id="topics"></div></div><div class="card"><h3>15 most common intents</h3><div id="top"></div><h3 style="margin-top:16px">10 rarest intents</h3><div id="rare"></div></div></div>
<details class="card"><summary>All intents, every split (table)</summary><div class="scroll"><table id="allintents"></table></div></details>
<h2>Sentence length and slots</h2><p><span class="key"></span>English<span class="key b"></span>Arabic. All splits, % of sentences.</p>
<div class="grid"><div class="card"><h3>Words per sentence</h3><div id="words"></div></div><div class="card"><h3>Slots per sentence</h3><div id="nslots"></div></div></div>
<h2>Slot types</h2><p><span class="key"></span>English<span class="key b"></span>Arabic. Training split, number of tagged values.</p>
<div class="card"><h3>20 most common</h3><div id="slots"></div><details><summary>All 55 slot types (table)</summary><div class="scroll"><table id="allslots"></table></div></details></div>
<h2>Arabic quality checks</h2><p class="mute">Crowd workers judged the localized sentences. Percent of individual judgments. English has no judgments.</p>
<div class="grid" id="quality"></div>
<h3 style="margin-top:20px">Examples where at least 2 judges said the intent does not match</h3>
<div class="card scroll"><table id="bad"></table></div>
</main><script id="d" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('d').textContent),S=D.stats,E=S['en-US'],A=S['ar-SA'];
const $=i=>document.getElementById(i),fmt=n=>n.toLocaleString('en-US'),pc=(a,b)=>(100*a/b).toFixed(1)+'%';
function el(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
function table(node,head,rows){const h=node.appendChild(el('tr'));head.forEach((x,i)=>h.appendChild(el('th',x,i?'n':'')));
 rows.forEach(r=>{const t=node.appendChild(el('tr'));r.forEach((x,i)=>t.appendChild(el('td',x,i?'n':'')))})}
function bars(id,items,unit=''){const max=Math.max(...items.flatMap(x=>x.slice(1)));items.forEach(([label,...v])=>{
 const r=$(id).appendChild(el('div',undefined,'row'));r.appendChild(el('span',label));const c=r.appendChild(el('div'));
 r.title=label+': '+v.map((n,i)=>(v.length>1?(i?'Arabic ':'English '):'')+fmt(+n.toFixed(1))+unit).join(', ');
 v.forEach((n,i)=>{const b=c.appendChild(el('div',undefined,'bar'+(i?' b':'')));b.appendChild(el('i')).style.width=(80*n/max)+'%';b.appendChild(el('small',fmt(+n.toFixed(1))+unit))})})}
[['Sentences per language',fmt(E.total)],['Intents',E.intents],['Topics',E.scenarios],['Slot types',E.slot_types],['Aligned EN and AR pairs',fmt(S.alignment.shared_ids)]]
 .forEach(([k,v])=>{const c=$('tiles').appendChild(el('div',undefined,'card'));c.appendChild(el('b',v));c.appendChild(el('span',k,'mute'))});
const tr=Object.entries(E.intent_counts.train).sort((a,b)=>b[1]-a[1]),big=tr[0],small=tr[tr.length-1];
const Q=A.quality,total=o=>Object.values(o).reduce((a,b)=>a+b,0);
const missing=tr.map(x=>x[0]).filter(i=>!(i in E.intent_counts.test));
[`Both languages align line by line: intent and split match for ${fmt(S.alignment.same_intent)} pairs; the set of slot types matches for ${pc(S.alignment.same_slot_set,S.alignment.shared_ids)}.`,
`Intents are very unbalanced: ${big[0]} has ${big[1]} training sentences, ${small[0]} has ${small[1]}. Report macro-F1 as well as accuracy.`,
`The test split has no examples of: ${missing.join(', ')||'none'}.`,
`${pc(E.slots_per['0'],E.total)} of English sentences have no slots.`,
`Arabic: judges answered "No" to "does the sentence match the intent?" in ${pc(Q.scores.intent_score['0'],total(Q.scores.intent_score))} of judgments. At least 2 judges said so for ${fmt(Q.majority_intent_mismatch.test)} of ${fmt(A.splits.test)} test sentences (${pc(Q.majority_intent_mismatch.test,A.splits.test)}). Report results with and without them.`,
`Test sentences that also appear in training (ignoring case and spacing): English ${E.test_seen} (${pc(E.test_seen,E.splits.test)}), Arabic ${A.test_seen} (${pc(A.test_seen,A.splits.test)}). Remove them from training.`,
`Training duplicates: English ${E.dup_train}, Arabic ${A.dup_train}. Sentences with conflicting intents: English ${E.conflict_train}, Arabic ${A.conflict_train}.`,
`Always guessing the most common test intent scores ${(100*E.majority).toFixed(1)}%. A trained model must beat this.`
].forEach(t=>$('findings').appendChild(el('li',t)));
table($('splits'),['Split','English','Arabic'],['train','dev','test'].map(s=>[s,fmt(E.splits[s]),fmt(A.splits[s])]));
bars('topics',Object.entries(E.scenario_counts));bars('top',tr.slice(0,15));bars('rare',tr.slice(-10));
table($('allintents'),['Intent','Train','Dev','Test'],tr.map(([i,n])=>[i,n,E.intent_counts.dev[i]||0,E.intent_counts.test[i]||0]));
const both=(k,keys,label)=>keys.map(x=>[label(x),100*(E[k][x]||0)/E.total,100*(A[k][x]||0)/A.total]);
bars('words',both('word_hist',[...Array(16)].map((_,i)=>i+1),x=>x==16?'16+':String(x)),'%');
bars('nslots',both('slots_per',[0,1,2,3,4,5],x=>x==5?'5+':String(x)),'%');
const sl=Object.keys(E.slot_counts);
bars('slots',sl.slice(0,20).map(n=>[n,E.slot_counts[n],A.slot_counts[n]||0]));
table($('allslots'),['Slot type','English','Arabic'],[...new Set([...sl,...Object.keys(A.slot_counts)])].map(n=>[n,E.slot_counts[n]||0,A.slot_counts[n]||0]));
const names={intent_score:['Matches the intent?',{1:'Yes',2:'Reasonable',0:'No'}],slots_score:['Slot tags correct?',{1:'Yes',2:'No slots',0:'No'}],
grammar_score:['Sounds natural?',{4:'Perfect',3:'Good enough',2:'Some errors',1:'Severe errors',0:'Nonsensical'}],spelling_score:['Spelling',{2:'All correct',1:'1-2 errors',0:'More than 2'}],
language_identification:['Languages in the sentence',null]};
const lang=k=>k.replace('target','Arabic').replace('english','English').split('|').join(' + ');
for(const [k,[title,m]] of Object.entries(names)){const o=Q.scores[k],c=$('quality').appendChild(el('div',undefined,'card'));c.appendChild(el('h3',title));c.appendChild(el('div')).id=k;
 const keys=m?Object.keys(m).sort((a,b)=>(o[b]||0)-(o[a]||0)):Object.keys(o).sort((a,b)=>o[b]-o[a]);bars(k,keys.map(x=>[m?m[x]:lang(x),100*(o[x]||0)/total(o)]),'%')}
const slotC=$('quality').appendChild(el('div',undefined,'card'));slotC.appendChild(el('h3','How slot values were adapted'));slotC.appendChild(el('div')).id='method';
bars('method',Object.entries(Q.slot_method).sort((a,b)=>b[1]-a[1]).map(([k,v])=>[k.replace('_',' + '),100*v/total(Q.slot_method)]),'%');
function sentence(annot,dir){const d=el('div');d.dir=dir;let last=0;for(const m of annot.matchAll(/\[\s*([^\[\]:]+?)\s*:\s*([^\[\]]*?)\s*\]/g)){
 d.append(annot.slice(last,m.index));const k=d.appendChild(el('mark'));k.appendChild(el('bdi',m[2]));k.appendChild(el('sub',m[1]));last=m.index+m[0].length}d.append(annot.slice(last));return d}
function options(id,all,vals){$(id).replaceChildren(new Option(all,''),...vals.map(v=>new Option(v,v)))}
const uniq=a=>[...new Set(a)].sort();options('topic','All topics',uniq(D.samples.map(s=>s.scenario)));options('intent','All intents',uniq(D.samples.map(s=>s.intent)));
const order=D.shuffled.map(i=>D.samples[i]);let limit=20;
function draw(){const t=$('topic').value,i=$('intent').value,q=$('q').value.trim().toLowerCase();
 const hit=order.filter(s=>(!t||s.scenario==t)&&(!i||s.intent==i)&&(!q||(s.en.utt+' '+s.ar.utt).toLowerCase().includes(q)));
 $('samples').replaceChildren(...hit.slice(0,limit).map(s=>{const r=el('tr');r.appendChild(el('td')).appendChild(el('code',s.intent));r.appendChild(el('td')).appendChild(sentence(s.en.annot,'ltr'));r.appendChild(el('td')).appendChild(sentence(s.ar.annot,'rtl'));return r}));
 $('count').textContent=`Showing ${Math.min(limit,hit.length)} of ${hit.length} matching samples`;$('more').disabled=limit>=hit.length}
$('topic').onchange=()=>{limit=20;options('intent','All intents',uniq(D.samples.filter(s=>!$('topic').value||s.scenario==$('topic').value).map(s=>s.intent)));draw()};
$('intent').onchange=$('q').oninput=()=>{limit=20;draw()};$('more').onclick=()=>{limit+=20;draw()};draw();
const f=D.samples.find(s=>s.intent=='alarm_set'&&s.en.slots.length)||D.samples[0];
$('target').textContent=['en','ar'].map(l=>'Input:  '+f[l].utt+'\nOutput: '+JSON.stringify({intent:f.intent,slots:f[l].slots.map(([name,value])=>({name,value}))})).join('\n\n');
const h=$('bad').appendChild(el('tr'));['Labelled intent','Arabic sentence','English source'].forEach(x=>h.appendChild(el('th',x)));
D.bad.forEach(b=>{const r=$('bad').appendChild(el('tr'));r.appendChild(el('td')).appendChild(el('code',b.intent));r.appendChild(el('td',b.ar)).dir='rtl';r.appendChild(el('td',b.en))});
</script></body></html>
"""


def read(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, f))}


def main(data_dir, stats_path, out_path):
    data = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    en, ar = (read(Path(data_dir) / f"{loc}.jsonl") for loc in ("en-US", "ar-SA"))
    rng = random.Random(42)
    flagged = [
        i
        for i, r in ar.items()
        if r["partition"] == "test" and sum(j["intent_score"] == 0 for j in r.get("judgments", [])) >= 2
    ]
    data["bad"] = [
        {"intent": ar[i]["intent"], "ar": ar[i]["utt"], "en": en[i]["utt"]}
        for i in rng.sample(flagged, min(10, len(flagged)))
    ]
    data["shuffled"] = rng.sample(range(len(data["samples"])), len(data["samples"]))
    # Escape "<" so dataset text can never close the script tag.
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    Path(out_path).write_text(TEMPLATE.replace("__DATA__", blob), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
