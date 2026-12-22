// Display attempted additions separately from committed edges. No private data.
(() => {
  'use strict';
  const id = window.rushActiveDemo?.()?.id;
  const mount = document.getElementById('labRun');
  if (!mount || !['mnist','genai'].includes(id)) return;
  const src = new URL(document.currentScript.src), digits = id === 'mnist';
  const files = digits ? ['digit-expanded','digit-start'] : ['cold-expanded','cold-wide','cold-start'];
  const labels = ['Majority vote', 'GPT-6 Luna (low)', 'Gemini 3.5 Flash-Lite', 'Haiku 5.5 (low)'];
  const link = name => new URL(name + '.json' + src.search,src).href;
  const pct = n => Number.isFinite(n) ? Number((100*n).toFixed(2))+'%' : '—';
  const esc = v => String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const read = async file => {
    const res = await fetch(link(file),{mode:'same-origin'});
    if (!res.ok) throw new Error('Missing study');
    const r = await res.json();
    if (r.area !== (digits ? 'MNIST_Digits' : 'Generative_AI') ||
        r.schema !== (digits ? 'rush.digit-start/1' : 'rush.cold-start/1') ||
        r.status !== 'completed' || r.n !== 200 || r.train_batch*r.steps.length !== (file.endsWith('-expanded') ? 200 : 80) ||
        r.models.length !== 3 || !r.steps.every((s,i)=>s.iteration===i+1 && typeof s.kept==='boolean'))
      throw new Error('Unexpected data');
    return r;
  };
  const host = document.createElement('section');
  host.id = 'coldGraph';
  host.setAttribute('aria-label','Learning a graph from scratch');
  mount.before(host);
  const heading = digits ? 'MNIST' : 'GenAI';
  const panel = rows => rows.find(r=>r.model==='panel');
  const rates = r => `${pct(r.recall)} recall · ${pct(r.fpr)} FPR`;
  const instructions = (label,value) => `<details><summary>${label}</summary><pre tabindex="0"><code>${esc(value)}</code></pre></details>`;
  function matrix(r) {
    const values = r.matrix;
    const digits = values.map((_,i)=>i);
    return `<p>Reference digit down the left. Predicted digit across the top. The last column counts three-way ties.</p>
      <div class="cg-grid" role="region" tabindex="0" aria-label="Scroll to read all digits">
        <table aria-label="Digit confusion matrix"><thead><tr><th>↓</th>${digits.map(d=>`<th>${d}</th>`).join('')}<th>Tie</th></tr></thead>
        <tbody>${values.map((row,i)=>`<tr><th>${i}</th>${row.map((n,j)=>`<td class="${i===j?'right':n?'miss':''}">${n||'·'}</td>`).join('')}<td>${r.ties_by_digit[i]||'·'}</td></tr>`).join('')}</tbody>
      </table></div>`;
  }
  const impactReport = fetch(link('training-impact'),{mode:'same-origin'})
    .then(res=>res.ok?res.json():null).catch(()=>null);
  async function trainingView(target,r) {
    const data = await impactReport, view=data?.[id];
    if (!target || !target.isConnected || data?.schema!=='rush.training-impact/1' || view?.run!==r.run_number) return;
    const sets = [view.all,...view.steps.map(s=>s.bins)];
    const valid = bins=>Array.isArray(bins) && bins.length===3 && bins.every(b=>
      ['n','correct','shown','fixed','lost'].every(k=>Number.isInteger(b[k]) && b[k]>=0 && b[k]<=b.n));
    if (sets.length!==6 || !sets.every(valid)) return;
    target.innerHTML=`<summary>Which training images changed?</summary>
      <label>First draft · <select id="cgBatch">${sets.map((_,i)=>`<option value="${i}">${i?'Step '+i:'All five steps'}</option>`).join('')}</select></label>
      <div id="cgImpact" aria-live="polite"></div>
      <p>Each image counts once. We compare the panel before and after the first draft in each batch. Shown counts images sent to the drafter.</p>
      <p>${esc(window.rushTrace.explanation)} Difficulty uses the golden label, so it cannot predict which unseen images will be hard.</p>
      <a href="${esc(link('training-impact'))}" download>Download counts (JSON)</a>`;
    target.hidden=false;
    const batch=target.querySelector('#cgBatch');
    function draw() {
      const bins=sets[+batch.value];
      const total=k=>bins.reduce((s,row)=>s+row[k],0);
      const before=total('correct'), n=total('n'), after=before+total('fixed')-total('lost');
      target.querySelector('#cgImpact').innerHTML=`<p><strong>${before} → ${after} right out of ${n}</strong> · ${total('fixed')} fixed · ${total('lost')} newly wrong</p>
        <table aria-label="First draft effect by initial difficulty"><thead><tr><th>Difficulty</th><th>Images</th><th>Shown</th><th>Fixed</th><th>Lost</th></tr></thead>
        <tbody>${bins.map((b,i)=>`<tr><th scope="row">${['0–&lt;25','25–&lt;50','50–100'][i]}</th><td>${b.n}</td><td>${b.shown}</td><td>${b.fixed}</td><td>${b.lost}</td></tr>`).join('')}</tbody></table>
        ${before===n?'<p>Every starting answer was correct. No change could pass the required training gain.</p>':''}`;
    }
    batch.addEventListener('change',draw);
    draw();
  }
  function show(r, file) {
    const area = host.querySelector('#coldBody');
    const attempts = r.steps.flatMap(s=>s.screens.map(t=>({s,t})));
    const kept = r.steps.filter(s=>s.kept).length;
    const initial = panel(r.start);
    const ids = ['panel', 'openai/gpt-6-luna-low','google/gemini-3.5-flash-lite','anthropic/claude-haiku-5-5-low'];
    const expanded = file.endsWith('-expanded');
    const totalTested = r.steps.filter(s=>s.validation).length;
    const summary = expanded
      ? `Of ${attempts.length} proposals, ${totalTested} reached validation. ${kept ? kept+' passed.' : 'The graph finished with the original question and no rules.'}`
      : digits
      ? 'Luna led with 193/200 correct. The 8 vs 9 proposal gained two validation answers, too little to rule out chance. The 6 vs 8 proposal lost two.'
      : r.run_number === 20
          ? 'The first rule lost five validation answers. The next batch already had 40/40 right.'
          : 'Two drafts improved the training vote. Both reduced recall on validation.';
    const caveat = expanded ? `<details><summary>How we separated the data</summary>
      <p>200 training images and 200 different validation images. We checked the original image hashes against past training and validation assignments, including earlier IDs. We replaced ${digits?'52':'3'} images in the previous validation set. Compare runs on their own data. The protected benchmark stayed closed.</p></details>` : `<p>Historical development run. A later audit found ${digits ? '52' : '3'} validation images used in training in earlier experiments. The training and validation sets were separate within this run.</p>`;
    area.innerHTML = `<p class="cg-result">${summary}</p><p>${r.steps.length} batches of ${r.train_batch} · ${attempts.length} proposals · <strong>${kept} kept</strong></p>
      <div class="cg-root">${esc(r.prompts.user)}</div>
      <p><b>Simple base prompt</b> · Majority vote<br> ${initial.correct} / 200 right<br>${rates(initial)}</p>
      ${digits ? `<p>${initial.ties} ties count as misses. Recall and FPR are averaged across all ten digits, treating each digit in turn as the positive class.</p>` : ''}
      <details id="cgScores"><summary>${digits?'Compare judges and digit errors':'Compare judges and costs'}</summary>
        <label>Judge <select id="cgJudge">${ids.map((model,i)=>`<option value="${model}">${labels[i]}</option>`).join('')}</select></label>
        <div id="cgScore" aria-live="polite"></div>
      </details>
      ${expanded ? '<details hidden id="cgTraining"></details>' : ''}
      ${caveat}
      <h4>Rule proposals</h4>
      <p>Choose a draft to inspect the rule. Dashed branches show proposals that stayed out of the graph.</p>
      <div class="cg-branches" role="group" aria-label="Proposed rules">${attempts.map(({s,t},i)=>{
        const live = t.passed && s.kept;
        return `<button type="button" class="${live?'kept':''}" data-node="${i}" aria-controls="cgDetail"><span>${s.iteration}.${t.attempt}</span>
          <span>${t.pair ? esc(t.pair.split('').join(' vs '))+' · ' : ''}${esc(t.node)}</span><small>${live?'Kept':t.passed?'Validation':'Training'}</small></button>`;
      }).join('')}</div>
      <div id="cgDetail" aria-live="polite"></div>
      <details><summary>Study record and prompts</summary>
        <p>${esc(r.experiment_id)} · $${r.cost_usd.toFixed(4)} estimated</p>
        <p>${r.train_batch*r.steps.length} training images and 200 separate development images. The protected benchmark stayed closed.</p>
        ${instructions('Judge',r.prompts.system+'\\n\\n'+r.prompts.user)}
        ${instructions('Drafter',r.prompts.writer)}
        <a href="${esc(link(file))}" download>Download results (JSON)</a>
      </details>
      <h4 class="cg-history">Earlier graph explorer</h4>`;
    if (expanded) trainingView(area.querySelector('#cgTraining'),r);
    const picker = area.querySelector('#cgJudge');
    function draw() {
      const row = r.start.find(v=>v.model===picker.value);
      area.querySelector('#cgScore').innerHTML = `<p>${row.correct} / 200 right · ${rates(row)}${digits && row.model==='panel'?` · ${row.ties} ties`:''} · $${row.cost_usd.toFixed(4)}</p>${digits?matrix(row):''}`;
    }
    picker.addEventListener('change',draw);
    draw();
    function select(i) {
      const {s,t}=attempts[i];
      area.querySelectorAll('[data-node]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.node===i)));
      area.querySelector('#cgDetail').innerHTML = `<h4>Step ${s.iteration}, draft ${t.attempt} · ${t.passed?s.kept?'Kept':'Rejected at validation':'Stopped in training'}</h4>
        <p>${esc(t.text)}</p>
        <p>Drafter saw ${s.anchors.errors} errors or disagreements and ${s.anchors.correct} correct controls, with images, confidence and visual cues.</p>
        <p>Training · ${t.fixed} fixed · ${t.newly_wrong} newly wrong</p>
        ${!t.passed && s.reason && s.screens.every(v=>!v.passed)?`<p>${esc(s.reason)}</p>`:''}
        ${t.passed && s.validation ? `<p><b>Development validation after rechecks</b><br>${s.validation.fixed} fixed · ${s.validation.lost} newly wrong<br>Recall ${pct(s.validation.before.recall)} → ${pct(s.validation.after.recall)}<br>FPR ${pct(s.validation.before.fpr)} → ${pct(s.validation.after.fpr)}${digits?`<br>Ties ${s.validation.before.ties} → ${s.validation.after.ties}`:''}</p>
        <p>${esc(s.reason)} Paired test p = ${s.validation.sign_p}.</p>
        <details><summary>What changed for each judge</summary>${ids.slice(1).map((id,index)=>{
          const a = s.baseline.find(v=>v.model===id), b = s.rows.find(v=>v.model===id);
          return `<p><b>${labels[index+1]}</b><br>Recall ${pct(a.recall)} → ${pct(b.recall)}<br>FPR ${pct(a.fpr)} → ${pct(b.fpr)}</p>`;
        }).join('')}</details>`:''}`;
    }
    area.querySelector('.cg-branches').addEventListener('click',event=>{
      const b = event.target.closest('button[data-node]');
      if (b) select(+b.dataset.node);
    });
    if (attempts.length) select(Math.max(0,attempts.findIndex(({t})=>t.passed)));
    else area.querySelector('#cgDetail').textContent='No valid rule reached training.';
  }
  Promise.all(files.map(async file=>{
    try {return {file, report:await read(file)};} catch {return null;}
  })).then(results=>{
    const available = results.filter(Boolean);
    if (!available.length) throw new Error('No verified report');
    const runs = available.map(r=>r.report);
    host.innerHTML = `<span class="ui-kicker">${heading} · Cold start</span><h3>From one question to a graph</h3>
      <select id="cgRun" aria-label="Cold-start study">${runs.map((r,i)=>`<option value="${i}">Run ${r.run_number} · ${r.steps.length} batches of ${r.train_batch}</option>`).join('')}</select>
      ${available.length===files.length ? '' : '<p role="status">Some studies are unavailable. Showing verified records.</p>'}
      <div id="coldBody"></div>`;
    const picker=host.querySelector('#cgRun');
    picker.addEventListener('change',()=>show(runs[+picker.value],available[+picker.value].file));
    show(runs[0],available[0].file);
    host.dataset.ready='true';
  }).catch(()=>{host.textContent='The cold-start record is unavailable. Earlier graphs are below.';});
})();
