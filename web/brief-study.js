// Public, aggregate-only cold-start record. Nothing here can launch an experiment.
(() => {
  'use strict';
  if (window.rushActiveDemo?.()?.id !== 'genai') return;
  const src = new URL(document.currentScript.src);
  const url = file => {
    const link = new URL(file + '.json', src);
    link.search = src.search;
    return link.href;
  };
  const read = async file => {
    const response = await fetch(url(file), {mode:'same-origin'});
    if (!response.ok) throw new Error('Missing comparison');
    return response.json();
  };
  const esc = v => String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const names = {
    panel:'Majority vote',
    'anthropic/claude-haiku-5-5-low':'Haiku 5.5 (low)',
    'openai/gpt-6-luna-low':'GPT-6 Luna (low)',
    'google/gemini-3.5-flash-lite':'Gemini 3.5 Flash-Lite',
    'google/gemini-3.1-flash-lite':'Gemini 3.1 Flash-Lite'
  };
  const money = n => '$' + n.toFixed(4);
  const avg = (rows,field) => rows.reduce((n,r) => n+r[field],0)/rows.length;
  const score = (rows,id) => {
    const r = rows.find(v => v.model === id);
    if (!r || r.unanswered !== 0 || ![r.caught,r.false_alarms].every(n=>Number.isInteger(n) && n >= 0 && n <= 100)
        || r.correct !== r.caught + 100 - r.false_alarms || !Number.isFinite(r.cost_usd)) throw new Error('Bad score');
    return r;
  };
  const line = (title,rows) => {
    const recall = avg(rows,'caught'), fpr = avg(rows,'false_alarms');
    return `<div class="bs-line"><span>${title}<small>${money(avg(rows,'cost_usd'))} / 200</small></span>
      <b style="--score:${recall}%">${recall}%</b><b style="--score:${fpr}%">${fpr}%</b></div>`;
  };
  const head = title => `<div class="bs-line bs-cols"><span>${title}</span><span>Recall</span><span>FPR</span></div>`;
  const record = (p,r) => `<p><b>Pass ${p.repeat}</b> · ${r.caught}% recall · ${r.false_alarms}% FPR · ${money(r.cost_usd)}
    <br><small>${esc(p.run_id)}${Number.isFinite(r.cached_tokens) ? ' · ' + r.cached_tokens.toLocaleString('en-US') + ' cached tokens' : ''}</small></p>`;
  const code = (caption, prompt) => `<details><summary>${caption}</summary><pre tabindex="0"><code>${esc(prompt)}</code></pre></details>`;
  function render(host,c,g) {
    const replay = c.replay;
    if (c.schema !== 'rush.cold-start/1' || c.status !== 'completed' || c.run_number !== 19 || c.n !== 200 ||
        c.steps.length !== 5 || c.start_edges !== 0 || c.start_nodes !== 1 || c.final_version !== 'v0.0' ||
        g.schema !== 'rush.cold-gemini/1' || g.n !== c.n || g.order !== c.order || g.question !== c.prompts.user ||
        g.passes.length !== 2 || replay?.official !== false || replay.passes.map(p => p.arm).join() !== 'question,rules,rules,question')
      throw new Error('Wrong study');
    const readers = ['panel', ...c.models];
    const gateSteps = c.steps.filter(s=>s.validation);
    const first = score(c.start,'panel');
    host.innerHTML = `<span class="ui-kicker">GenAI · Run 19 · Cold start</span>
      <h3>Simple base prompt</h3>
      <blockquote>${esc(c.prompts.user)}</blockquote>
      <p>Zero starting rules. Each judge returned a label, confidence and a short visual reason. The saved reason is limited to 25 tokens.</p>
      <h4>First reading · ${first.correct} of 200 right</h4>
      ${head('Judge') + readers.map(id=>line(names[id],[score(c.start,id)])).join('')}
      <p class="bs-help">Recall counts AI images caught out of 100. False positive rate (FPR) counts real photos flagged out of 100. Two of three votes decide. Costs are estimates.</p>
      ${code('Read the exact judge prompt', c.prompts.system + '\n\n' + c.prompts.user)}
      <div class="bs-outcome" id="coldVersions"><h4>Gemini Flash-Lite · Matched comparison</h4>
        <p>Two extra passes per version on the same 200 images. Only 3.5 participated in training.</p>
        ${head('Average') + g.models.map(id=>line(names[id],g.passes.map(p=>score(p.rows,id)))).join('')}
        <details><summary>Both readings and cache use</summary>
          ${g.models.map(id=>`<b>${names[id]}</b>${g.passes.map(p=>record(p,score(p.rows,id))).join('')}`).join('')}
          <a href="${esc(url('cold-gemini'))}" download>Download Gemini results (JSON)</a></details>
      </div>
      <h4>Did optimization improve the graph?</h4>
      <p>${gateSteps.length} of 5 steps reached validation. No rule passed the gate. The active graph still has zero rules.</p>
      <div id="coldSteps" role="group" aria-label="Rule attempts">${c.steps.map(s=>
        `<button type="button" data-step="${s.iteration}" aria-controls="coldDetail">${s.iteration}<small>${s.validation?'Gate':'Train'}</small></button>`).join('')}</div>
      <div id="coldDetail" aria-live="polite"></div>
      <a href="#lab-drafter">Inspect the drafter’s inputs and proposed rules →</a>
      <div class="bs-outcome"><h4>What if we used both rules?</h4>
        <p>Separate check with the two rules that passed training. These rules stayed inactive. The rows average two fresh readings each, in reverse order on the second pass.</p>
        <label class="bs-picker">Judge<select id="coldJudge">${readers.map(id=>`<option value="${id}">${names[id]}</option>`).join('')}</select></label>
        <div id="coldComparison" aria-live="polite"></div>
        <h4>What if AI images are rare?</h4>
        <label class="bs-picker">AI share<select id="coldShare">
          <option value="0.1">0.1%</option><option value="1" selected>1%</option>
          <option value="5">5%</option><option value="10">10%</option><option value="50">50%</option>
        </select></label>
        <div id="coldProjection" aria-live="polite"></div>
        <p class="bs-help">Illustration per 10,000 images, assuming the measured rates hold. Precision is the share of flags that are correct. Only 100 distinct real photos were tested twice, so small FPR changes need a larger check.</p>
        ${code('Read the two rules in context',replay.user)}
      </div>
      <details><summary>Study design and run records</summary>
        <p>Five batches of 16 training images. The drafter saw up to ten misclassified or disputed examples and five correct examples per step. Each draft needed a net gain on its own batch. A batch starting at 16/16 had no room to pass.</p>
        <p>Validation used the same 200 development images, ten per request. Changed decisions were rechecked twice with their original groups. The starting rates can shift. Neither the benchmark nor the holdout was used.</p>
        <p>Estimated costs · ${money(c.cost_usd)} for Run 19 including ${money(c.drafter_cost_usd)} for drafting, ${money(replay.cost_usd)} for the two-rule comparison and ${money(g.cost_usd)} for Gemini.</p>
        <p>${esc(c.experiment_id)} · First reading ${esc(c.passes[0].run_id)}</p>
        <a href="${esc(url('cold-start'))}" download>Full aggregate record (JSON)</a>
        <p><a href="${esc(url('brief-study'))}" download>Legacy graph checks and stopped runs 17–18 (JSON)</a></p>
      </details>`;
    function select(s) {
      const v = s.validation, a = s.anchors;
      host.querySelectorAll('#coldSteps button').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.step===s.iteration)));
      host.querySelector('#coldDetail').innerHTML = `<h4>Step ${s.iteration} · ${v?'Rejected at validation':'Stopped in training'}</h4>
        <p>${esc(s.rule || s.screens.at(-1)?.rule || 'No valid draft')}</p>
        ${v ? `<p><b>Recall ${v.before.caught}% → ${v.after.caught}%</b> · FPR ${v.before.false_alarms}% → ${v.after.false_alarms}%</p>
          <p>${v.fixed} fixed · ${v.lost} newly wrong after rechecks. ${esc(s.reason)}</p>` :
          `<p>${s.screens[0]?.baseline.find(r=>r.model==='panel')?.correct===16?'The panel started at 16/16. Individual judges still made mistakes.':esc(s.reason)}</p>`}
        <p class="bs-help">${a.images} training images · ${a.panel_errors} majority errors · ${a.minority_errors} disagreements · ${a.correct} correct controls</p>`;
    }
    host.querySelector('#coldSteps').addEventListener('click',e=>{
      const b = e.target.closest('button[data-step]');
      if (b) select(c.steps[+b.dataset.step-1]);
    });
    select(c.steps[0]);
    const judge = host.querySelector('#coldJudge');
    const share = host.querySelector('#coldShare');
    function project() {
      const positive = Number(share.value) * 100;
      host.querySelector('#coldProjection').innerHTML = ['question','rules'].map(arm => {
        const rows = replay.passes.filter(p => p.arm === arm).map(p => score(p.rows,judge.value));
        const tp = positive * avg(rows,'caught') / 100;
        const fp = (10000 - positive) * avg(rows,'false_alarms') / 100;
        const precision = tp + fp ? Math.round(100 * tp / (tp+fp)) + '%' : '—';
        return `<p><b>${arm === 'question' ? 'Simple base prompt' : 'Two draft rules'}</b><br>${Math.round(tp)} caught · ${Math.round(fp)} false alarms · ${precision} precision</p>`;
      }).join('');
    }
    share.addEventListener('change',project);
    function compare() {
      project();
      const section = (arm,title) => {
        const pairs = replay.passes.filter(p=>p.arm===arm).sort((a,b)=>a.repeat-b.repeat);
        const rows = pairs.map(p=>score(p.rows,judge.value));
        return [line(title,rows), `<b>${title}</b>${pairs.map((p,i)=>record(p,rows[i])).join('')}`];
      };
      const simple = section('question','Simple base prompt'), both = section('rules','Two draft rules');
      host.querySelector('#coldComparison').innerHTML = head('Average') + simple[0] + both[0] +
        `<details><summary>Both readings and costs</summary>${simple[1]}${both[1]}</details>`;
    }
    judge.addEventListener('change',compare);
    compare();
  }
  async function start() {
    const pane = document.getElementById('lab-prompt');
    if (!pane || document.getElementById('briefStudy')) return;
    const host = document.createElement('section');
    host.id = 'briefStudy';
    host.setAttribute('aria-label','GenAI cold start');
    host.textContent = 'Loading cold start…';
    pane.prepend(host);
    try {
      const [c,g] = await Promise.all([read('cold-start'),read('cold-gemini')]);
      render(host,c,g);
      host.dataset.ready = 'true';
    } catch {
      host.textContent = 'The cold-start comparison is unavailable. The earlier checks are below.';
    }
  }
  window.addEventListener('rush:judge-ready',start);
})();
