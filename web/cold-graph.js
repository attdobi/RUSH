// Display attempted additions separately from committed edges. No private data.
(() => {
  'use strict';
  const id = window.rushActiveDemo?.()?.id;
  const mount = document.getElementById('labRun');
  if (!mount || !['mnist','genai'].includes(id)) return;
  const src = new URL(document.currentScript.src), digits = id === 'mnist';
  const files = digits ? ['digit-start'] : ['cold-wide','cold-start'];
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
        r.status !== 'completed' || r.n !== 200 || r.train_batch*r.steps.length !== 80 ||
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
  function show(r, file) {
    const area = host.querySelector('#coldBody');
    const attempts = r.steps.flatMap(s=>s.screens.map(t=>({s,t})));
    const kept = r.steps.filter(s=>s.kept).length;
    const initial = panel(r.start);
    const ids = ['panel', 'openai/gpt-6-luna-low','google/gemini-3.5-flash-lite','anthropic/claude-haiku-5-5-low'];
    area.innerHTML = `<p>${r.steps.length} batches of ${r.train_batch} · ${attempts.length} proposals · <strong>${kept} kept</strong></p>
      <div class="cg-root">${esc(r.prompts.user)}</div>
      <p><b>Simple base prompt</b> · Majority vote<br> ${initial.correct} / 200 right<br>${rates(initial)}</p>
      ${digits ? `<p>${initial.ties} ties count as misses. Recall and FPR are averaged across all ten digits, treating each digit in turn as the positive class.</p>` : ''}
      <details id="cgScores"><summary>${digits?'Compare judges and digit errors':'Compare judges and costs'}</summary>
        <label>Judge <select id="cgJudge">${ids.map((model,i)=>`<option value="${model}">${labels[i]}</option>`).join('')}</select></label>
        <div id="cgScore" aria-live="polite"></div>
      </details>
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
        <p>80 training images and 200 separate development images. The protected benchmark stayed closed.</p>
        ${instructions('Judge',r.prompts.system+'\\n\\n'+r.prompts.user)}
        ${instructions('Drafter',r.prompts.writer)}
        <a href="${esc(link(file))}" download>Download results (JSON)</a>
      </details>
      <h4 class="cg-history">Earlier graph explorer</h4>`;
    const picker = area.querySelector('#cgJudge');
    function draw() {
      const row = r.start.find(v=>v.model===picker.value);
      area.querySelector('#cgScore').innerHTML = `<p>${row.correct} / 200 right · ${rates(row)} · $${row.cost_usd.toFixed(4)}</p>${digits?matrix(row):''}`;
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
        ${t.passed && s.validation ? `<p><b>Development validation after rechecks</b><br>${s.validation.fixed} fixed · ${s.validation.lost} newly wrong<br>Recall ${pct(s.validation.before.recall)} → ${pct(s.validation.after.recall)}<br>FPR ${pct(s.validation.before.fpr)} → ${pct(s.validation.after.fpr)}</p>
        <p>${esc(s.reason)} Paired test p = ${s.validation.sign_p}.</p>`:''}`;
    }
    area.querySelector('.cg-branches').addEventListener('click',event=>{
      const b = event.target.closest('button[data-node]');
      if (b) select(+b.dataset.node);
    });
    if (attempts.length) select(Math.max(0,attempts.findIndex(({t})=>t.passed)));
    else area.querySelector('#cgDetail').textContent='No valid rule reached training.';
  }
  Promise.all(files.map(read)).then(runs=>{
    host.innerHTML = `<span class="ui-kicker">${heading} · Cold start</span><h3>From one question to a graph</h3>
      <select id="cgRun" aria-label="Cold-start study">${runs.map((r,i)=>`<option value="${i}">Run ${r.run_number} · ${r.steps.length} batches of ${r.train_batch}</option>`).join('')}</select>
      <p class="cg-result">${digits
        ? 'Luna led with 193/200 right. Both rules fixed a training error. The 8 vs 9 rule gained two validation answers, too little to rule out chance. The 6 vs 8 rule lost two.'
        : 'Neither run improved the starting policy. With 40 training images per step, the first rule lost five validation answers. The next batch already had 40/40 right.'}</p>
      <div id="coldBody"></div>`;
    const picker=host.querySelector('#cgRun');
    picker.addEventListener('change',()=>show(runs[+picker.value],files[+picker.value]));
    show(runs[0],files[0]);
    host.dataset.ready='true';
  }).catch(()=>{host.textContent='The cold-start record is unavailable. Earlier graphs are below.';});
})();
