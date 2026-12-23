// A private read-only pane. Request only the active study, never put a login in history or storage.
(() => {
  'use strict';
  const lab = document.querySelector('#policyEvolution'), host = document.querySelector('#trainingTraces');
  const demo = window.rushActiveDemo?.()?.id;
  if (!window.rushArchive || !host || !lab || !['genai','mnist'].includes(demo) || !window.rushTrace) return;
  if (window.rushActiveDemo().task) return; // The published studies read digits.
  const {stats, paired, order, explanation} = window.rushTrace;
  const get = id => host.querySelector('#tt'+id);
  const esc = s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const pct = n=>Number.isFinite(n)?Number((100*n).toFixed(1))+'%':'—';
  const label = s=>s==='gen_ai'?'AI':s==='not_gen_ai'?'Photo':esc(s);
  const name = m=>m.includes('luna')?'Luna':m.includes('gemini')?'Gemini':m.includes('haiku')?'Haiku':esc(m);
  const methods = {random:'Random',uncertain:'Low confidence'};
  const button = (id,title,extra='')=>`<button type="button" id="tt${id}" ${extra}>${title}</button>`;
  const field = (id,title,options)=>`<select id="tt${id}" aria-label="${title}">${Object.entries(options)
    .map(([k,v])=>`<option value="${esc(k)}">${esc(v)}</option>`).join('')}</select>`;
  const thumb = r=>/^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(r.thumb)
    ? `<img loading="lazy" src="${r.thumb}" alt="Training image ${esc(r.id)}">` : 'No preview';
  const studies = demo==='mnist'?{mnist:'Graph 15'}:{genai:'Graph 21',tree:'Tree splits'};
  let study=demo, data, authorization='', pending, revision=0, rows=[], limit, index;
  const tree=()=>study==='tree';
  function show(state,html) {
    host.dataset.state=state;
    host.innerHTML=html;
  }
  function clear() {
    revision++;
    pending?.abort();
    get('Dialog')?.close();
    authorization='';
    data=null;
    rows=[];
  }
  function lock(message='') {
    clear();
    show('locked',`<div class="tt-access"><div><strong>Private training images</strong>
      <span role="status">${message || 'The images and each judge’s answers need the RUSH download login.'}</span>
      <a href="#lab-drafter">See the proposed rules without a login →</a></div>
      <input type="text" autocomplete="off" id="ttUser" aria-label="Username" placeholder="Username" autocapitalize="none" spellcheck="false">
      <input type="password" autocomplete="off" id="ttCode" aria-label="Password" placeholder="Password" spellcheck="false">
      ${button('Unlock','Unlock','class="ui-btn--primary"')}</div>`);
  }
  function unlock() {
    const user=get('User').value.trim(), secret=get('Code').value;
    if (!user || user.includes(':')) return get('User').focus();
    if (!secret) return get('Code').focus();
    get('User').value='';
    get('Code').value='';
    const bytes=new TextEncoder().encode(user+':'+secret);
    load(study,'Basic '+btoa(Array.from(bytes,b=>String.fromCharCode(b)).join('')));
  }
  async function load(which,key) {
    if (!Object.hasOwn(studies,which) || !key) return;
    clear();
    const stamp=revision;
    pending=new AbortController();
    study=which;
    show('loading',`<div class="tt-access"><span role="status">Loading training images…</span>${button('Lock','Cancel')}</div>`);
    try {
      const res=await fetch('/api/training-traces?study='+which,{
        method:'GET',mode:'same-origin',credentials:'same-origin',redirect:'error',cache:'no-store',
        headers:{Authorization:key},signal:pending.signal
      });
      if (revision!==stamp) return;
      if (res.status===401 || res.status===403) return lock('Check your RUSH download login and try again.');
      if (res.status===429) return lock('Too many attempts. Wait before trying again.');
      if (!res.ok) throw new Error();
      const report=await res.json();
      if (revision!==stamp) return;
      if (report.schema!==1 || report.demo!==demo || report.run!==({genai:21,mnist:15,tree:'tree'})[study] ||
          !Array.isArray(report.images) || report.images.length!==(tree()?80:200)) throw new Error();
      data=report;
      authorization=key;
      controls();
    } catch {
      if (revision!==stamp) return;
      clear();
      show('unavailable',`<div class="tt-access"><span role="status">Training images unavailable.</span>${button('Retry','Retry')}</div>`);
    }
  }

  function controls() {
    const models=data.images[0].before.map(v=>v.model);
    const sort={difficulty:'Hardest first',consensus:'Least agreement',confidence:'Least confident',
      impact:'Most changes',net:'Most fixes, net',harm:'Most losses, net',
      ...(!tree() && {panel:'Panel gains',reverse:'Panel losses'}),id:'Image number'};
    show('ready',`<div class="tt-tools">
      ${field('Study','Training run',studies)}
      ${field('Sort','Sort images',sort)}
      ${button('Toggle','Filters','aria-expanded="false" aria-controls="ttFilters"')}
      ${button('Lock','Lock','aria-label="Lock training images"')}
      </div>
      <div id="ttFilters" hidden>
      ${field('Filter','Show images',{all:'All images',sent:'Sent to drafter',wrong:'Any initial error',miss:'All wrong',
        disagree:'Split votes',fixed:'A judge improved',lost:'A judge regressed',changed:'Any fix or loss'})}
      ${field('Who','Judge',{all:'All judges',...Object.fromEntries(models.map(m=>[m,name(m)]))})}
      ${field('Attempt',tree()?'Splitter examples':'Draft',tree()?{1:'Random',2:'Low confidence'}:{1:'First draft',2:'Second draft'})}
      ${tree()?'':field('Step','Training batch',['All steps','Step 1','Step 2','Step 3','Step 4','Step 5'])}
      </div>
      <div id="ttTotals" role="status"></div>
      <div id="ttGrid"></div>
      ${button('More','Show more images')}
      <details class="tt-help"><summary>Scoring and run IDs</summary>
      <p>${esc(explanation)}</p>
      <p>${tree()?'Difficulty uses the direct answers. Luna’s split confidence describes the branch taken. Gemini kept no split.':
      'Each draft is compared to the original votes in that batch. Only steps that retried have a second draft. A three-way tie counts as a miss.'}
      Net change counts fixes minus newly wrong answers for the same judges.</p>
      ${tree()?data.runs.map(r=>`<p>${name(r.model)} · ${esc(methods[r.method])} · ${esc(r.experiment_id)}</p>`).join(''):esc(data.experiment_id)}
      </details>
      <dialog id="ttDialog" aria-labelledby="ttTitle"><div class="tt-nav">
      ${button('Prev','‹','aria-label="Previous image"')}${button('Next','›','aria-label="Next image"')}
      <strong id="ttTitle"></strong>${button('Close','×','aria-label="Close image"')}</div>
      <div id="ttDetail"></div></dialog>`);
    get('Study').value=study;
    get('Study').hidden=demo==='mnist';
    get('Dialog').addEventListener('close',()=>{ if (get('Detail')) get('Detail').replaceChildren(); });
    update();
  }

  function update() {
    const who=get('Who').value, attempt=+get('Attempt').value, step=+(get('Step')?.value||0), filter=get('Filter').value;
    const selected=v=>who==='all'||v.model===who;
    const pool=[];
    for (const r of data.images) {
      const edit=r.attempts.find(a=>a.attempt===attempt);
      if (!edit || (step && step!==r.iteration)) continue;
      const before=r.before.filter(selected),after=edit.after.filter(selected);
      const metrics=stats(before,r.gold), changes=paired(before,after,r.gold);
      const sent=tree()?before.some(v=>edit.shown_by.includes(v.model)):r.shown;
      if ({all:true,sent,wrong:metrics.correct<metrics.n,miss:metrics.correct===0,disagree:metrics.top<metrics.n,
        fixed:changes?.fixed,lost:changes?.lost,changed:changes?.impact}[filter]) {
        pool.push({r,id:r.id,edit,before,after,sent,metrics,...metrics,...changes});
      }
    }
    rows=order(pool,get('Sort').value);
    const panel=who==='all'&&!tree();
    const fixed=rows.reduce((n,r)=>n+(panel?Number(r.panel===1):r.fixed||0),0);
    const lost=rows.reduce((n,r)=>n+(panel?Number(r.panel===-1):r.lost||0),0);
    const side=panel?'Panel':tree()?'Luna':name(who);
    get('Toggle').textContent='Filters'+(who!=='all'||filter!=='all'||step||attempt!==1?' •':'');
    get('Totals').innerHTML=rows.length?`<b>${rows.length} ${rows.length===1?'image':'images'}</b>
      ${rows[0].impact==null?' · No split kept':`<span>${side} · <b class="tt-good">${fixed} fixed</b> · <b class="tt-bad">${lost} lost</b></span>`}`
      :'No matching images. Try changing the filters.';
    limit=0;
    get('Grid').replaceChildren();
    more();
  }

  function outcome(row) {
    if (row.impact==null) return 'No split';
    const original=row.before.filter(v=>row.after.some(a=>a.model===v.model));
    const was=stats(original,row.r.gold).correct>original.length/2;
    const now=stats(row.after,row.r.gold).correct>row.after.length/2;
    return `<span class="tt-badge ${now?'tt-good':'tt-bad'}">${now?(was?'Stayed right':'Fixed'):(was?'New miss':'Still wrong')}</span>`;
  }
  function more() {
    const next=Math.min(limit+24,rows.length);
    get('Grid').insertAdjacentHTML('beforeend',rows.slice(limit,next).map((row,j)=>{
      const {r,metrics:m}=row;
      const prior=row.before.filter(v=>row.after.some(a=>a.model===v.model));
      const correct=stats(prior,r.gold).correct;
      const change=prior.length?`${correct} → ${correct+row.net} right`:'Direct only';
      return `<button type="button" class="tt-card" data-tt-image="${limit+j}" aria-haspopup="dialog">
        <span class="tt-photo">${thumb(r)}<span>#${esc(r.id)}</span></span>
        <span class="tt-pair"><b>Gold · ${label(r.gold)}</b>${outcome(row)}</span>
        <span class="tt-pair">Difficulty ${Math.round(m.difficulty)}<strong>${m.n===1?(m.correct?"Right":"Wrong"):m.top+"/"+m.n+" agree"}</strong></span>
        <span class="tt-meter"><i style="width:${Math.round(m.difficulty)}%"></i></span>
        <span class="tt-pair">${pct(m.confidence)} conf. <strong>${change}</strong></span>
        </button>`;
    }).join(''));
    limit=next;
    get('More').hidden=limit>=rows.length;
  }

  function open(i) {
    const row=rows[i];
    if (!row) return;
    index=i;
    const {r,edit,before,after,sent}=row;
    const vote=v=>`<b class="${v.label===r.gold?'tt-good':'tt-bad'}">${label(v.label)} · ${pct(v.confidence)}</b>`;
    get('Title').textContent='Image #'+r.id;
    get('Prev').disabled=i===0;
    get('Next').disabled=i===rows.length-1;
    get('Detail').innerHTML=`<div class="tt-preview">${thumb(r)}
      <div class="tt-pair"><b>Gold · ${label(r.gold)}</b>${outcome(row)}</div>
      <p>${tree()?methods[edit.method]+' examples':'Step '+r.iteration+' · Draft '+edit.attempt} · ${sent?'Sent to drafter':'Not shown'}</p></div>
      <div class="tt-evidence">
      ${before.map(v=>{
        const a=after.find(x=>x.model===v.model);
        return `<section><strong>${name(v.model)}</strong>${tree()?' · '+(edit.shown_by.includes(v.model)?'Shown':'Not shown'):''}
          <p>Before · ${vote(v)}<br>${esc(v.reason)}</p>
          <p>After · ${a?vote(a)+'<br>'+esc(a.reason):'No split kept'}</p></section>`;
      }).join('')}
      ${after.length?`<section><b>${tree()?'Luna’s question':'Proposed rule'}</b><p>${esc(edit.rule)}</p></section>`:''}
      </div>`;
    if (!get('Dialog').open) get('Dialog').showModal();
    get('Dialog').scrollTop=0;
  }

  host.addEventListener('change',e=>{
    if (e.target.id==='ttStudy') load(e.target.value,authorization);
    else if (data && e.target.matches('select')) update();
  });
  host.addEventListener('keydown',e=>{
    if (e.target.id==='ttUser' && e.key==='Enter') { e.preventDefault(); get('Code').focus(); }
    if (e.target.id==='ttCode' && e.key==='Enter') { e.preventDefault(); unlock(); }
    if (!get('Dialog')?.open) return;
    if (e.key==='ArrowRight') open(index+1);
    if (e.key==='ArrowLeft') open(index-1);
  });
  host.addEventListener('click',e=>{
    const b=e.target.closest('button');
    if (!b) return;
    if (b.dataset.ttImage!=null) return open(+b.dataset.ttImage);
    switch (b.id) {
      case 'ttRetry': lock(); break;
      case 'ttUnlock': unlock(); break;
      case 'ttLock': lock(); get('User').focus({preventScroll:true}); break;
      case 'ttToggle':
        get('Filters').hidden=!get('Filters').hidden;
        b.setAttribute('aria-expanded',String(!get('Filters').hidden));
        break;
      case 'ttMore': more(); break;
      case 'ttPrev': open(index-1); break;
      case 'ttNext': open(index+1); break;
      case 'ttClose': get('Dialog').close(); break;
    }
  });
  function activate() {
    if (lab.dataset.labMode==='history') {
      if (!host.dataset.state) lock();
    } else {
      if (get('Dialog')?.open) get('Dialog').close();
      if (host.dataset.state==='locked') lock();
    }
  }
  new MutationObserver(activate).observe(lab,{attributes:true,attributeFilter:['data-lab-mode']});
  window.addEventListener('pagehide',()=>{ if (host.dataset.state) lock(); });
  activate();
})();
