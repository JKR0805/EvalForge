"""Build a self-contained HTML page for verifying golden-set drafts.

    python scripts/golden_review.py data/golden/drafts data/golden/drafts/review.html
    python scripts/golden_review.py data/golden/drafts/topup data/golden/drafts/topup/review.html         --corpus data/golden/corpus.jsonl --topup

Each card shows one draft question with every judged passage in full (evidence span
highlighted) and a grade selector per passage; unanswerable questions show the passages most
likely to contain an answer, each with an "answer is here" box. The reviewer marks Accept, Fix
or Reject and exports a JSON file of decisions. Progress is kept in the browser's local storage
until exported. Text is inserted with textContent, never as HTML.
"""

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html><meta charset="utf-8"><title>__TITLE__</title>
<style>
:root{--ok:#2a7a3b;--fix:#b7791f;--rej:#b03030;--line:#d4d4cf}
body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f5f5f2;color:#1d1d1b}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:8px 16px;
 display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header b{font-size:16px}#stat{color:#555}
main{max-width:1100px;margin:0 auto;padding:8px 16px 80px}
.help{background:#fff;border:1px solid var(--line);border-radius:6px;padding:10px 14px;margin:12px 0;font-size:14px}
.card{background:#fff;border:1px solid var(--line);border-left:6px solid var(--line);border-radius:6px;margin:14px 0;padding:12px 14px}
.card.a{border-left-color:var(--ok)}.card.f{border-left-color:var(--fix)}.card.r{border-left-color:var(--rej)}
.meta{color:#666;font-size:13px}.q{width:100%;box-sizing:border-box;font:600 15px system-ui;padding:6px;margin:6px 0}
.p{border-top:1px dashed var(--line);padding:8px 0}.p .t{white-space:pre-wrap}.p .h{font-size:13px;color:#444;margin-bottom:4px}
mark{background:#ffe28a}select,input,button{font:inherit}
button{padding:4px 12px;margin-right:6px;cursor:pointer;border:1px solid #aaa;background:#fafafa;border-radius:4px}
button.on.a{background:var(--ok);color:#fff}button.on.f{background:var(--fix);color:#fff}button.on.r{background:var(--rej);color:#fff}
.note{width:100%;box-sizing:border-box;margin-top:6px}details{margin-top:6px}summary{cursor:pointer;color:#444}
.filter{margin-left:auto}
</style>
<header><b>__TITLE__</b><span id=stat></span>
<label>Reviewer <input id=who style="width:150px"></label>
<button id=exp>Export decisions (.json)</button>
<label class=filter>Show <select id=show><option value=all>all</option><option value=todo>to do</option>
<option value=f>fix</option><option value=r>rejected</option></select></label></header>
<main><div class=help>__INTRO__For each question: check it has one clear answer, that every passage marked 1 or 2 deserves
its grade (2 = states the answer or a needed part of it; 1 = on the exact point but does not state it), and that the
highlighted span is the evidence. Change a grade with its selector, edit the question if needed, then press
<b>Accept</b> (as is), <b>Fix</b> (accepted with your edits) or <b>Reject</b>. For an <i>unanswerable</i>
question, tick "answer is here" on any passage that does answer it (that question is then rejected).
Export when done and send the file back.</div><div id=app></div></main>
<script>
const DATA=__DATA__;
const KEY='__KEY__';
let S=JSON.parse(localStorage.getItem(KEY)||'{}');
const who=document.getElementById('who');who.value=S._who||'';who.oninput=()=>{S._who=who.value;save()};
function st(q){return S[q.query_id]||(S[q.query_id]={d:'',text:q.text,grades:{},found:[],note:''})}
function save(){localStorage.setItem(KEY,JSON.stringify(S));stat()}
function stat(){const c={a:0,f:0,r:0,'':0};DATA.forEach(q=>c[st(q).d]++);
 document.getElementById('stat').textContent=`accepted ${c.a} · fixed ${c.f} · rejected ${c.r} · to do ${c['']} of ${DATA.length}`}
function el(tag,attrs,...kids){const e=document.createElement(tag);Object.assign(e,attrs||{});kids.forEach(k=>e.append(k));return e}
function passageText(text,span){const t=el('div',{className:'t'});const i=span?text.indexOf(span):-1;
 if(i<0){t.textContent=text;return t}
 t.append(text.slice(0,i),el('mark',{textContent:span}),text.slice(i+span.length));return t}
function passage(q,s,p){const box=el('div',{className:'p'});
 const head=el('div',{className:'h'});head.append(el('b',{textContent:p.doc_id}),' · '+p.title+'  ');if(p.note)head.append(el('i',{textContent:'['+p.note+'] '}));
 if(q.category==='unanswerable'){const cb=el('input',{type:'checkbox',checked:s.found.includes(p.doc_id)});
  cb.onchange=()=>{s.found=cb.checked?[...s.found,p.doc_id]:s.found.filter(x=>x!==p.doc_id);save()};
  head.append(el('label',{},cb,' answer is here'))}
 else{const sel=el('select');[2,1,0].forEach(g=>sel.append(el('option',{value:g,textContent:'grade '+g})));
  sel.value=(p.doc_id in s.grades)?s.grades[p.doc_id]:p.grade;
  sel.onchange=()=>{s.grades[p.doc_id]=+sel.value;save()};head.append(sel)}
 box.append(head,passageText(p.text,p.span));return box}
function card(q){const s=st(q);const c=el('div',{className:'card '+s.d});c.dataset.id=q.query_id;
 c.append(el('div',{className:'meta',textContent:`${q.query_id} · ${q.category} · difficulty ${q.difficulty}`+(q.notes?` · ${q.notes}`:'')}));
 const ta=el('textarea',{className:'q',rows:2,value:s.text});ta.oninput=()=>{s.text=ta.value;save()};c.append(ta);
 const pos=q.passages.filter(p=>p.grade>0||q.category==='unanswerable'),zero=q.passages.filter(p=>p.grade===0&&q.category!=='unanswerable');
 pos.forEach(p=>c.append(passage(q,s,p)));
 if(zero.length){const d=el('details');d.append(el('summary',{textContent:`${zero.length} pooled passage(s) judged not relevant (open to check)`}));
  zero.forEach(p=>d.append(passage(q,s,p)));c.append(d)}
 const bar=el('p');[['a','Accept'],['f','Fix'],['r','Reject']].forEach(([k,l])=>{
  const b=el('button',{textContent:l,className:k+(s.d===k?' on':'')});b.onclick=()=>{s.d=s.d===k?'':k;save();render()};bar.append(b)});
 const note=el('input',{className:'note',placeholder:'note (why fixed or rejected)',value:s.note});note.oninput=()=>{s.note=note.value;save()};
 c.append(bar,note);return c}
function render(){const f=document.getElementById('show').value;const app=document.getElementById('app');
 const y=window.scrollY;app.replaceChildren(...DATA.filter(q=>{const d=st(q).d;return f==='all'||(f==='todo'?d==='':d===f)}).map(card));
 window.scrollTo(0,y);stat()}
document.getElementById('show').onchange=render;
document.getElementById('exp').onclick=()=>{if(!who.value.trim()){alert('Enter your name first.');return}
 const out={reviewer:who.value.trim(),exported_at:new Date().toISOString(),decisions:{}};
 DATA.forEach(q=>{const s=st(q);out.decisions[q.query_id]={decision:{a:'accept',f:'fix',r:'reject','':'todo'}[s.d],
  text:s.text,grades:s.grades,answer_found_in:s.found,note:s.note}});
 const a=el('a',{href:URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'})),download:'golden_review_decisions.json'});a.click()};
render();
</script>"""


TOPUP_INTRO = (
    "<b>Label top-up (dev only).</b> These are the passages that one of the four systems ranked in "
    "its top 3 but that were never judged. The drafted grades are shown: passages drafted as relevant "
    "are open, the rest are under the fold. Change any grade that is wrong; use Reject only if the "
    "question itself is broken (for example it has two different correct answers). "
)


def main(src: Path, out: Path, corpus_path: Path | None = None, topup: bool = False) -> None:
    d = Path(src)
    corpus_path = corpus_path or d.parent / "corpus.jsonl"
    corpus = {json.loads(x)["doc_id"]: json.loads(x) for x in corpus_path.open(encoding="utf-8")}
    queries = [json.loads(x) for x in (d / "queries_review.jsonl").open(encoding="utf-8")]
    qrels: dict[str, list[dict[str, object]]] = {}
    for x in (d / "qrels_review.jsonl").open(encoding="utf-8"):
        r = json.loads(x)
        qrels.setdefault(r["query_id"], []).append(r)
    context = json.loads((d / "unanswerable_context.json").read_text(encoding="utf-8"))
    data = []
    for q in queries:
        if q["category"] == "unanswerable":
            ps = [
                {
                    "doc_id": i,
                    "title": corpus[i]["title"],
                    "text": corpus[i]["text"],
                    "grade": 0,
                    "span": "",
                }
                for i in context.get(q["query_id"], [])
            ]
        else:
            ps = [
                {
                    "doc_id": r["doc_id"],
                    "title": corpus[r["doc_id"]]["title"],
                    "text": corpus[r["doc_id"]]["text"],
                    "grade": r["grade"],
                    "span": r["evidence_span"],
                    "note": r.get("note", ""),
                }
                for r in qrels.get(q["query_id"], [])
            ]
        data.append({**q, "passages": ps})
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("__TITLE__", "Golden set label top-up" if topup else "Golden set review")
    page = page.replace("__KEY__", "evalforge-golden-topup" if topup else "evalforge-golden-review")
    page = page.replace("__INTRO__", TOPUP_INTRO if topup else "")
    Path(out).write_text(page.replace("__DATA__", blob), encoding="utf-8")
    print(f"wrote {out}: {len(data)} questions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("drafts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--topup", action="store_true", help="label top-up page with its own storage")
    a = ap.parse_args()
    main(a.drafts, a.out, a.corpus, a.topup)
