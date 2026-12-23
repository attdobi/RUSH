// Separate from the historical tree explorer. No item IDs, images or provider calls.
(() => {
  'use strict';
  const mount = document.getElementById('treeReportMount');
  const demo = window.rushActiveDemo?.()?.id;
  const area = {genai:'Generative_AI', mnist:'MNIST_Digits'}[demo];
  if (!area || !mount || demo !== 'genai') return;
  const src = new URL(document.currentScript.src);
  const url = new URL('tree-study.json' + src.search, src).href;
  const names = {'decisions/gpt-6-luna':'GPT-6 Luna', 'decisions/gemini-decision-2':'Gemini Decision 2'};
  const esc = v => String(v ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const count = x => Number.isInteger(x) && x>=0 ? String(x) : '—';
  const pct = (x,digits=3) => Number.isFinite(x) ? Number((100*x).toFixed(digits))+'%' : '—';
  const cost = x => Number.isFinite(x) ? '$'+x.toFixed(4) : '—';
  const time = x => Number.isFinite(x) ? Number(x.toFixed(1))+' s' : '—';
  const label = value => ({gen_ai:'AI', not_gen_ai:'Photo'}[value] || value);
  const host = document.createElement('section');
  host.id = 'treeStudy';
  host.setAttribute('aria-label','Tree growth study');

  function comparison(r, n) {
    const final = r.nodes.length===1 ? {...r.final, cost_usd:0, wall_s:null} : r.final;
    const row = (name, key, format = count) => `<tr><th scope="row">${name}</th>` +
      [r.direct, final].map(s => `<td>${esc(format(s[key]))}</td>`).join('') + '</tr>';
    return `<table aria-label="Direct question and final tree on the same development images">
      <thead><tr><th scope="col">On ${count(n)} images</th><th scope="col">Direct</th><th scope="col">Tree</th></tr></thead>
      <tbody>${row('Correct', 'correct')}${row('Recall ↑', 'recall', pct)}${row('FPR ↓', 'fpr', pct)}
      ${row('Unanswered','unanswered')}${row('Est. cost','cost_usd',cost)}${row('Time','wall_s',time)}</tbody></table>
      <p>Tree vs. direct question<br><b>${count(r.fixed)}</b> corrected · <b>${count(r.lost)}</b> newly wrong</p>
      <details><summary>Direct question and measures</summary><p>“${esc(r.direct_question)}”</p>
      <p>${demo==='mnist' ? 'Recall and false positive rate (FPR) are averaged over the ten digits.' :
        'Recall measures how many AI images were caught. FPR measures how many real photos were flagged.'}
      Higher recall and lower FPR are better. Cost and time cover evaluation. Training is separate.</p></details>`;
  }

  function buildTree(r) {
    const map = new Map(r.nodes.map(node => [node.id,node]));
    let nQuestions = 0;
    const titles = new Map();
    function draw(id) {
      const node = map.get(id);
      if (!node) throw new Error('Missing branch');
      const title = node.question ? 'Q'+(++nQuestions) : label(node.label);
      titles.set(id,title);
      const button = `<button type="button" data-ts-node="${id}" aria-controls="tsDetail"
        class="${node.question?'ts-q':'ts-label'}" aria-label="${esc(node.question ? title+' · '+node.question : 'Prediction · '+title)}">${esc(title)}</button>`;
      if (!node.question) return button;
      return button + `<div class="ts-fork">
        <div class="ts-arm"><span>Yes</span>${draw(id+'.y')}</div>
        <div class="ts-arm"><span>No</span>${draw(id+'.n')}</div></div>`;
    }
    const tree = draw('r');
    if (titles.size !== r.nodes.length) throw new Error('Disconnected tree');
    return {map,titles,tree,nQuestions};
  }

  function diagram({map,titles,tree,nQuestions}) {
    const stage = host.querySelector('#tsStage');
    stage.innerHTML = `<h4>Final tree · ${nQuestions} ${nQuestions===1?'question':'questions'}</h4>
      <div class="ts-scroll"><div class="ts-tree" role="group" aria-label="Choose a question or prediction">${tree}</div></div>
      <div id="tsDetail" aria-live="polite"></div>`;
    function choose(id) {
      const node = map.get(id);
      const path = id.split('.').slice(1).map((answer,i) =>
        titles.get(id.slice(0,1+i*2))+' '+(answer==='y'?'Yes':'No'));
      path.push(titles.get(id));
      stage.querySelectorAll('[data-ts-node]').forEach(b => {
        b.setAttribute('aria-pressed', String(b.dataset.tsNode===id));
        b.classList.toggle('ts-path', id.startsWith(b.dataset.tsNode + '.'));
      });
      const text = node.question || (nQuestions ? 'This path predicts '+label(node.label)+'.' : 'No split was kept. Every image receives this label without an API call.');
      stage.querySelector('#tsDetail').innerHTML = `<b>${esc(path.join(' → '))}</b><p>${esc(text)}</p>`;
    }
    stage.querySelectorAll('[data-ts-node]').forEach(b => b.addEventListener('click', () => choose(b.dataset.tsNode)));
    choose('r');
  }

  function trial(s) {
    const rates = key => pct(s.before[key])+' → '+pct(s.after[key]);
    const gate = s.before && s.after ? `<p><b>Validation after rechecks</b><br>
        Recall ${rates('recall')} · FPR ${rates('fpr')}<br>
        ${count(s.fixed)} fixed · ${count(s.lost)} newly wrong · ${Number.isFinite(s.p)?'paired p = '+s.p:'paired test unavailable'}</p>` :
      '<p>No split reached validation.</p>';
    const candidates = s.candidates.map(c => `<li>${esc(c.question)}
      <small>${c.question===s.chosen?'Selected · ':''}Gini gain ${Number.isFinite(c.gini) ? c.gini.toFixed(4) : '—'}
      ${c.reason ? ' · '+esc(c.reason) : ''}</small></li>`).join('');
    return `<h4>Step ${count(s.k)} · ${s.status==='accepted'?'Split kept':'No split kept'}</h4>
      <p>${count(s.seen)} training images so far · ${count(s.examples)} examples for the drafter · ${cost(s.cost_usd)}</p>
      ${s.chosen ? `<p class="ts-choice">${esc(s.chosen)}</p>` : ''}${gate}<p>${esc(s.reason)}</p>
      ${candidates ? `<details><summary>Questions tested (${s.candidates.length})</summary>
        <p>Higher Gini gain means the two branches separated the training labels more clearly.</p>
        <ol>${candidates}</ol></details>` : ''}`;
  }

  function sampling(pilot) {
    if (!pilot || demo!=='genai') return '';
    const arms = ['random','uncertain'].map(method => pilot.arms.find(a => a.method===method));
    if (!arms.every(a => a && a.step && a.n===12 && Array.isArray(a.step.candidates))) return '';
    const methods = ['Random','Low confidence'];
    const difference = (key,metric) => {
      const delta = Number(((arms[1].final[key]-arms[0].final[key])*100).toFixed(2));
      return metric+' '+(delta>0?'+':'')+delta+' percentage points';
    };
    const row = (name, read) => `<tr><th scope="row">${name}</th>`+
      arms.map(a => `<td>${read(a)}</td>`).join('')+'</tr>';
    return `<div class="ts-sampling"><h4>Does picking uncertain examples help?</h4>
      <p>We tested two first splits on the same ${count(pilot.scan_n)} training images. The drafter saw six AI images and six real photos
      in each test, chosen at random or by the model’s lowest confidence in its direct answers. The drafter never saw the confidence scores. Scoring the training set cost ${cost(pilot.scan_cost_usd)}.</p>
      <table aria-label="How examples were chosen for the first split">
        <thead><tr><th scope="col">12 examples</th><th scope="col">Random</th><th scope="col">Least sure</th></tr></thead>
        <tbody>${row('Mean confidence',a => pct(a.mean_confidence, 1))}
        ${row('Direct errors',a => count(a.errors))}
        ${row('Split kept',a => a.step.status==='accepted'?'Yes':'No')}
        ${arms.some(a=>a.final) ? row('Recall',a=>pct(a.final?.recall,1))+row('FPR',a=>pct(a.final?.fpr,1)) : ''}
        ${row('Est. cost',a => cost(a.cost_usd))}</tbody></table>
      <p>${arms.every(a=>a.final) ? `Both questions were checked again on their own. Low confidence compared with random · ${difference('recall','recall')} · ${difference('fpr','FPR')}.` :
         'Neither group produced a question that cleared the training checks.'}</p>
      ${arms.map((a,i) => `<details data-ts-method="${a.method}"><summary>${methods[i]} · first split</summary>
        ${trial(a.step)}<p>Run · ${esc(a.experiment_id)}</p>
        ${a.nodes ? `<a href="?demo=genai&amp;tree=${encodeURIComponent(a.experiment_id)}#policy-tree">Explore this trial →</a>` : ''}
        ${a.companion_refusals ? `<p>${count(a.companion_refusals)} refusals involved other questions in the same calls. The kept question was answered every time.</p>` : ''}
        ${a.final ? `<p>Fresh reading · ${count(a.final.correct)} / 200 correct · ${cost(a.final.cost_usd)}<br>${esc(a.final_id)}</p>` : ''}</details>`).join('')}</div>`;
  }

  function render(study) {
    const {runs, n, train_n, batch} = study;
    const diagrams = runs.map(buildTree);
    const buttons = runs.map((r,i) =>
      `<button type="button" data-ts-run="${i}" aria-controls="tsReport">${esc(names[r.model] || r.model)}</button>`).join('');
    host.innerHTML = `<div class="ts-heading"><div><span class="ui-kicker">${demo==='mnist'?'MNIST':'GenAI'} · Decisions API</span>
      <h3>Does a tree beat one question?</h3></div>
      <div role="group" aria-label="Choose a model" class="ts-switch">${buttons}</div></div>
      <details><summary>How the splitter learns</summary>
      <p>Each tree started by calling every image AI-generated. The first split had to beat that constant prediction. Both methods used the same ${count(n)} development images for evaluation.</p>
      <p>One starting prediction can cover two true classes. Each step added 20 training images. The drafter saw matched errors and correct examples from one leaf and proposed up to five questions. We could retry one previous question. The router answered them together per image.</p>
      <p>Gini gain measures how well the answers separate the true labels. Questions had to pass checks for sample size, shortcuts and chance. Only the best eligible split went to validation.</p>
      <p>On 100 AI images and 100 real photos, a first split needed complete answers, both labels and a paired gain over the starting 100/200. Later splits had a three-point tolerance for recall and FPR. We scored the final tree again without the discarded questions. The benchmark stayed closed.</p>
      </details>
      <div id="tsReport"></div>`;
    const runButtons = host.querySelectorAll('[data-ts-run]');
    function choose(i) {
      const r = runs[i];
      runButtons.forEach(b => b.setAttribute('aria-pressed',String(+b.dataset.tsRun===i)));
      host.querySelector('#tsReport').innerHTML = `<div class="ts-pair"><div>${comparison(r,n)}</div>
        <div><div id="tsStage"></div>
        <a href="?demo=genai&amp;tree=${encodeURIComponent(r.experiment_id)}#policy-tree">Explore this tree →</a></div></div><h4>How the tree grew</h4>
        <p>${count(train_n)} training images · batches of ${count(batch)} · ${cost(r.cost_usd)} estimated training cost</p>
        <div role="group" aria-label="Choose a training step" class="ts-switch ts-steps">${r.steps.map((s,j) =>
          `<button type="button" data-ts-step="${j}" aria-controls="tsTrial">Step ${count(s.k)}<small>${s.status==='accepted'?'Kept':'Skipped'}</small></button>`).join('')}</div>
        <div id="tsTrial" aria-live="polite"></div>
        ${sampling(r.sampling)}
        <details><summary>Run records</summary><p>Direct question · ${esc(r.direct_id)}<br>Tree growth · ${esc(r.experiment_id)}
          ${r.final_id ? `<br>Final reading · ${esc(r.final_id)}` : ''}
          ${r.sampling?.scan_id ? `<br>Training questions · ${esc(r.sampling.scan_id)}` : ''}</p>
          <a href="${esc(url)}" download>Download results (JSON)</a></details>`;
      diagram(diagrams[i]);
      const steps = host.querySelectorAll('[data-ts-step]');
      function show(j) {
        steps.forEach(b => b.setAttribute('aria-pressed',String(+b.dataset.tsStep===j)));
        host.querySelector('#tsTrial').innerHTML = trial(r.steps[j]);
      }
      steps.forEach(b => b.addEventListener('click', () => show(+b.dataset.tsStep)));
      if (steps.length) show(Math.max(0,r.steps.findIndex(s=>s.after)));
    }
    runButtons.forEach(b => b.addEventListener('click', () => choose(+b.dataset.tsRun)));
    choose(0);
  }

  // Share the same checked download with the diagram picker. The report belongs in Findings.
  window.rushTreeStudy = fetch(url,{mode:'same-origin'}).then(res => {
    if (!res.ok) throw new Error('Missing tree study');
    return res.json();
  }).then(data => {
    if (data.schema !== 'rush.tree-study/1') throw new Error('Unknown tree study');
    const study = data.studies.find(s => s.area===area);
    if (!study) return;
    const validScore = score => Number.isInteger(score.correct) && score.correct>=0 && score.correct<=study.n &&
      [score.recall,score.fpr].every(rate => rate===null || (Number.isFinite(rate) && rate>=0 && rate<=1));
    if (!Number.isInteger(study.n) || study.n<=0 || !study.runs.length || !study.runs.every(r =>
        validScore(r.direct) && validScore(r.final) && r.steps.every(s => Array.isArray(s.candidates)))) {
      throw new Error('Invalid study');
    }
    for (const run of study.runs) {
      for (const trial of run.sampling?.arms || []) {
        if (trial.nodes) buildTree(trial);
      }
    }
    render(study);
    host.dataset.ready = 'true';
    mount.appendChild(host);
    return study;
  }).catch(() => {
    host.textContent = 'The tree study is unavailable.';
    mount.appendChild(host);
    return null;
  });
})();
