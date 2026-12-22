// Runs inside a private offline HTML file. All records and thumbnails are embedded.
(() => {
  'use strict';
  const el=id=>document.getElementById(id);
  const studies=JSON.parse(el('records').textContent);
  const {order, keys, stats, paired, explanation}=window.rushTrace;
  const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const pct=n=>Number.isFinite(n) ? (n*100).toFixed(1)+'%' : '—';
  const name=s=>/luna/.test(s)?'Luna':/gemini/.test(s)?'Gemini':'Haiku';
  const label=s=>esc(({gen_ai:'AI',not_gen_ai:'Photo'})[s] || s);
  const field=(id,title,items)=>'<label>'+title+'<select id="'+id+'">'+Object.entries(items)
    .map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+'</option>').join('')+'</select></label>';
  el('explain').textContent=explanation+' The score uses the initial votes. A correction earns +1, a newly wrong answer −1. Net change compares the same judges on the same image. Panel change uses a strict majority, so ties count as misses. These are observed changes on training images, not estimates of causal influence on validation.';
  let study, tree, shown=24, rows=[];
  function controls(index) {
    study=studies[index]; tree=study.run==='tree';
    const judges=study.images[0].before.map(v=>v.model);
    const sorts={...keys};
    if (tree) { delete sorts.panel; delete sorts.reverse; }
    el('controls').innerHTML=field('study','Dataset and run',['GenAI · Graph 21','GenAI · Tree splits','MNIST · Graph 15'])+
      field('attempt',tree?'Splitter examples':'Which draft',tree?{1:'Random',2:'Low confidence'}:{1:'First draft',2:'Second draft'})+
      field('who','Judge',{all:'All judges',...Object.fromEntries(judges.map(m=>[m,name(m)]))})+
      (tree?'':field('step','Training batch',['All batches','Step 1','Step 2','Step 3','Step 4','Step 5']))+
      field('filter','Show',{all:'All images',shown:'Shown to writer',miss:'Any initial error',disagree:'Split votes',fixed:'A judge improved',lost:'A judge regressed',flips:'Any fix or loss'})+
      field('sort','Sort images',sorts);
    el('study').value=index;
    el('controls').onchange=e=>e.target.id==='study'?controls(+e.target.value):update();
    update();
  }
  function update() {
    const filter=el('filter').value, who=el('who').value, step=Number(el('step')?.value||0);
    const selected=v=>who==='all'||v.model===who;
    const pool=[];
    for (const r of study.images) {
      const edit=r.attempts.find(a=>a.attempt===+el('attempt').value);
      if (!edit || (step && step!==r.iteration)) continue;
      const before=r.before.filter(selected), after=edit.after.filter(selected);
      const metrics=stats(before,r.gold), changes=paired(before,after,r.gold);
      const sent=tree?before.some(v=>edit.shown_by.includes(v.model)):r.shown;
      const include={all:true,shown:sent,miss:metrics.correct<metrics.n,disagree:metrics.top<metrics.n,
        fixed:changes?.fixed,lost:changes?.lost,flips:changes?.impact};
      if (include[filter]) pool.push({r,id:r.id,edit,before,after,sent,...metrics,...changes});
    }
    rows=order(pool,el('sort').value);
    const sum=key=>rows.reduce((s,r)=>s+(r[key]||0),0);
    const delta=rows.some(r=>r.impact!=null)?' · '+sum('fixed')+' fixed · '+sum('lost')+' newly wrong (judge votes)':'';
    const explanation=tree?'Direct votes set difficulty. Only Luna selected a split. Its after score is branch confidence. Gemini has no after score.':
      'Each image appears once for the selected draft. Retries compare with the same original answers. Batches without a retry are absent from the second draft.';
    el('stats').innerHTML='<b>'+rows.length+' images · '+sum('sent')+' shown'+delta+'</b><p>'+explanation+'</p>'+
      (tree?'<details><summary>Split run IDs</summary>'+study.runs.map(r=>'<p>'+name(r.model)+' · '+esc(r.method)+' · '+esc(r.experiment_id)+'</p>').join('')+'</details>':'<small>'+esc(study.experiment_id)+'</small>');
    shown=24;
    el('grid').replaceChildren();
    draw(0);
  }
  function card(row) {
    const {r,before,after,edit,sent}=row;
    const vote=v=>'<span class="'+(v.label===r.gold?'good':'bad')+'">'+label(v.label)+' '+pct(v.confidence)+'</span>';
    const details=before.map(v=>{
      const a=after.find(x=>x.model===v.model);
      return '<p><b>'+name(v.model)+'</b> · '+vote(v)+' → '+(a?vote(a):'No split')+
        (tree?'<br>Shown for '+esc(v.sampled.join(', ')||'neither group'):'')+
        (v.reason?'<br>Before · '+esc(v.reason):'')+(a?.reason?'<br>After · '+esc(a.reason):'')+'</p>';
    }).join('');
    const impact=row.impact==null?'No selected split':row.fixed+' fixed · '+row.lost+' newly wrong'+
      (row.n===3?' · Panel '+(row.panel>0?'improved':row.panel<0?'regressed':'unchanged'):'');
    const tag=tree?'Split '+edit.attempt:'Step '+r.iteration+' · Draft '+edit.attempt;
    const score=Math.round(row.difficulty);
    const photo=/^data:image\/jpeg;base64,[a-zA-Z0-9+/=]+$/.test(r.thumb)?'<img loading="lazy" alt="Training image '+r.id+'" src="'+r.thumb+'">':'';
    return '<article>'+photo+'<small>#'+r.id+' · '+tag+' · '+(sent?'Shown to writer':'Not shown')+'</small>'+
      '<h2><span>Gold · '+label(r.gold)+'</span><span>Difficulty '+score+'</span></h2>'+
      '<div class="track"><i style="width:'+score+'%"></i></div><p>'+row.top+'/'+row.n+' agree · '+pct(row.confidence)+' confidence</p>'+
      '<b>'+impact+'</b><details><summary>Rule, votes and reasons</summary>'+esc(edit.rule)+details+'</details></article>';
  }
  function draw(start) {
    el('grid').insertAdjacentHTML('beforeend',rows.slice(start,shown).map(card).join(''));
    el('more').hidden=shown>=rows.length;
  }
  el('more').onclick=()=>{shown+=24;draw(shown-24);};
  controls(0);
})();
