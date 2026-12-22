// Static prompt inspector. Never fetch private vote records or launch a judge.
(() => {
  'use strict';
  const src = new URL(document.currentScript.src);
  const demo = window.rushActiveDemo?.()?.id;
  if (!window.rushArchive || !['genai', 'mnist'].includes(demo)) return; // These studies are archived.
  if (window.rushActiveDemo().task) return; // The published studies read digits.
  const url = name => {
    const file = new URL(name + '.json', src);
    file.search = src.search;
    return file.href;
  };
  const load = async name => {
    const response = await fetch(url(name), {mode: 'same-origin'});
    if (!response.ok) throw new Error('Missing prompt data');
    return response.json();
  };
  const esc = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
  const labels = {
    apply: 'Short KG · label only', plain: 'Question alone', standard: 'Detailed KG · original',
    compact_kg: 'KG attached only', evidence: 'Short KG + evidence', direct: 'Decisions · no rules',
    priors: 'Allow visual knowledge', balanced: 'Also remove the default to real',
    warm: 'Detailed KG · cache on', cold: 'Detailed KG · cache off',
    short_again: 'Question alone · repeat', kg_again: 'Question + KG · repeat',
    reminder: 'Detailed KG + final reminder', last: 'Question after the KG'
  };
  const aliases = {warm:'standard',cold:'standard',short_again:'plain',kg_again:'compact_kg',last:'last'};
  const modelIds = {'': 'openai/gpt-6-luna-low', gemini_: 'google/gemini-3.1-flash-lite', haiku_: 'anthropic/claude-haiku-5-5-low'};
  const models = {'': 'GPT-6 Luna (low)', 'gemini_':'Gemini 3.1 Flash-Lite', 'haiku_':'Claude Haiku 5.5 (low)'};
  const primary = ['plain', 'standard', 'apply', 'compact_kg', 'evidence'];
  const count = n => Number.isSafeInteger(n) && n >= 0;
  const details = (label, text) => '<details><summary>' + label + '</summary><pre tabindex="0"><code>' + esc(text) + '</code></pre></details>';
  const explanations = {
    apply: 'The short prompt explicitly asks the judge to use the graph. It returns just the image ID and label.',
    plain: 'A single question and two labels. No policy or examples.',
    compact_kg: 'The same question with the full graph attached. The question does not explicitly tell the judge to use the graph.',
    standard: 'The old prompt forbids outside knowledge and requires quotes, a rule ID and a justification. The policy defaults to real when evidence is insufficient.',
    evidence: 'A shorter instruction asks for a label, a one-sentence explanation and supporting rule evidence.',
    direct: 'OpenAI Decisions sends one image per request. A yes probability of at least 50% means AI. No routing or reasoning setting.',
    priors: 'The original instructions now let the judge use its visual knowledge. The graph stays unchanged.',
    balanced: 'Visual knowledge is allowed. Two clauses in the graph now require a choice without defaulting to real.',
    warm: 'Only the shared prompt is eligible for caching. The judge makes a new decision for each image.',
    cold: 'Same instructions and images. No cache breakpoints, reads or writes.',
    reminder: 'The original instructions with a final reminder to choose the more likely origin.',
    last: 'The short question follows the graph, immediately before the images.'
  };
  // The question every new run starts from, as the latest cold start recorded it.
  const judgeName = id => window.rushRunPicker?.modelName?.(id) || id.split('/').pop();
  const percent = n => Number((100*n).toFixed(2)) + '%';
  function current(host, study) {
    const digits = demo === 'mnist';
    const {system, user, writer} = study.prompts;
    if (study.base_version !== 'v0.0' || study.area !== (digits ? 'MNIST_Digits' : 'Generative_AI') ||
        ![system, user, writer].every(s => typeof s === 'string' && s) ||
        !study.start.every(r => count(r.correct) && r.correct <= study.n)) throw new Error('Unexpected study');
    host.innerHTML = `<span class="ui-kicker">What these runs began with</span>
      <h3>What the judges are asked</h3>
      <blockquote>${esc(user)}</blockquote>
      <p>All three judges get this question with no rules attached. Each returns ${digits ? 'a digit' : 'a label'}, its confidence and one short visual cue. A run then tests one rule at a time.</p>
      <table class="ja-start" aria-label="First reading of the starting question"><thead><tr><th scope="col">Run ${study.run_number}, before any rule</th><th scope="col">Right</th><th scope="col">Recall</th><th scope="col"><abbr title="False positive rate">FPR</abbr></th></tr></thead>
        <tbody>${study.start.map(r => `<tr${r.model === 'panel' ? ' class="ja-panel"' : ''}><th scope="row">${r.model === 'panel' ? 'All three, by majority' : esc(judgeName(r.model))}</th><td>${r.correct} of ${study.n}</td><td>${percent(r.recall)}</td><td>${percent(r.fpr)}</td></tr>`).join('')}</tbody></table>
      ${digits ? '<p class="ja-guide">Recall and FPR average all ten digits.</p>' : ''}
      ${details('Read the exact judge instructions', 'System\n' + system + '\n\nUser\n' + user)}
      <div id="judgeDrafter">${details('Read the drafter’s instructions', writer)}</div>
      <div class="ja-links"><a href="#findings">See the rules it proposed and the results →</a>${digits ? '' : '<a href="#lab-drafter">Inspect the drafter →</a>'}</div>`;
  }
  function requestText(t, key, model) {
    const record = t.genai[aliases[key] || key];
    if (key === 'direct') return 'Image instruction\n' + record.user + '\n\nYes or no\n' + record.question;
    let text = model === 'gemini_' ? record.system + '\n\n' + record.user :
      'System\n' + record.system + '\n\nUser\n' + record.user;
    for (const [marker, policy] of Object.entries(t.policies)) text = text.replace(marker, () => policy);
    return text + '\n\n' + t.captions.map(s => s + '\n[image]').join('\n');
  }
  function render(host, t, data) {
    if (t.schema !== 'rush.judge-prompts/1') throw new Error('Unknown template');
    if (demo === 'mnist') {
      host.innerHTML = details('Read the batch instructions',t.mnist.system + '\n\n' + t.mnist.user);
      return;
    }
    if (data.schema !== 'rush.judge-audit/1' || data.area !== 'Generative_AI' || data.n !== 200 ||
        data.passes.length !== 24 || !data.passes.every(r => [r.caught,r.false_alarms,r.unanswered,r.correct,r.requests,r.fixed,r.broken].every(count)
        && r.unanswered === 0 && r.caught <= 100 && r.false_alarms <= 100 && r.correct === r.caught + 100 - r.false_alarms
        && Number.isFinite(r.cost_usd) && r.cost_usd >= 0 && /^\d{8}T\d{6}-[a-f0-9]{8}$/.test(r.run_id))) throw new Error('Bad score');
    const byKey = new Map(data.passes.map(r => [r.key,r]));
    const keys = model => model ? primary : Object.keys(labels);
    for (const model of Object.keys(models)) {
      for (const key of keys(model)) if (!byKey.has(model + key)) throw new Error('Missing pass');
    }
    const panel = new Map(data.panel.map(r => [r.key,r]));
    const recheck = new Map(data.release.rows.map(r => [r.model,r]));
    for (const r of [...panel.values(), ...recheck.values()]) {
      if (![r.caught,r.false_alarms,r.correct].every(count) || r.unanswered !== 0 ||
          r.correct !== r.caught + 100 - r.false_alarms) throw new Error('Incomplete check');
    }
    const rates = r => `${r.caught}% recall · ${r.false_alarms}% FPR`;
    host.innerHTML = `<div class="ja-head"><h3>What did the judge see?</h3>
      <select id="judgeReader" aria-label="Judge">${Object.entries(models).map(([id,label]) => `<option value="${id}">${label}</option>`).join('')}</select></div>
      <p>These checks led to the simple question above. Same 100 AI images and 100 real photos, ten per call on the standard APIs, with Gemini 3.1 Flash-Lite. Select a row to see the instructions and labels.</p>
      <div id="judgeRows" role="group" aria-label="Prompt comparisons"></div>
      <details id="judgePanel"><summary>How did the three judges vote together?</summary>
        <p>Two votes decide each label. The same 200 images were used throughout.</p>
        <dl class="ja-facts">${primary.map(k => `<div><dt>${labels[k]}</dt><dd>${rates(panel.get(k))}</dd></div>`).join('')}
        <div><dt>Short KG · repeat</dt><dd>${rates(recheck.get('panel'))}</dd></div></dl>
        <p>The short prompt fixed ${panel.get('apply').fixed} errors and introduced ${panel.get('apply').broken} versus the detailed prompt in the first comparison. The repeat used the updated worker. Both runs used the same starting graph.</p></details>
      <p class="ja-guide">Higher recall catches more AI images. Lower false positive rate (FPR) protects real photos.</p>
      <label id="judgeOther"><span>More Luna checks</span><select id="judgeVariant"></select></label>
      <div id="judgeDetail" aria-live="polite"></div>
      <div class="ja-links"><a href="${esc(url('luna-audit'))}" download>Scores and repeat (JSON)</a></div>`;
    const q = s => host.querySelector(s);
    const reader = q('#judgeReader'), rows = q('#judgeRows'), extra = q('#judgeVariant');
    const fmt = n => count(n) ? n.toLocaleString('en-US') : 'Not recorded';
    function select(key) {
      const model = reader.value, r = byKey.get(model + key);
      for (const b of rows.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.choice === key));
      extra.value = primary.includes(key) ? '' : key;
      const title = key === 'direct' ? 'GPT-6 Luna · Decisions API' : labels[key];
      const record = t.genai[aliases[key] || key];
      const short = record.question || (key === 'last' ? t.genai.plain.user : record.user.split('\n')[0]);
      const input = requestText(t, key, model);
      const changes = r.fixed + r.broken ? `Compared with the detailed prompt, <b>${r.fixed}</b> errors were fixed and <b>${r.broken}</b> answers became wrong.` : '';
      const counts = [['AI caught',r.caught],['AI missed',100-r.caught],['False alarms',r.false_alarms],['Real cleared',100-r.false_alarms]];
      const facts = [['Run ID',r.run_id],['Requests',r.requests],['Unanswered',r.unanswered],['Estimated cost','$'+r.cost_usd.toFixed(4)],
        ['Peak input tokens per request',fmt(r.inputs_max)],['Peak output tokens per request',fmt(r.outputs_max)],
        ['Cache read tokens',fmt(r.cached_tokens)],['Cache write tokens',fmt(r.write_tokens)]];
      if (key === 'apply') facts.push(['Repeat run', data.release.run_id]);
      if (count(r.normal_stops)) facts.push(['Normal completions', r.normal_stops + ' / ' + r.requests]);
      if (count(r.exact_quotes)) facts.push(['Exact quote in cited primary rule',r.exact_quotes + ' / 200']);
      q('#judgeDetail').innerHTML = `<div class="ja-title"><h4>${title}</h4><strong>${r.correct} / 200 right</strong></div>
        <p>${explanations[key] || explanations[aliases[key]]}</p>
        <blockquote>${esc(short)}</blockquote>
        ${key === 'apply' ? `<p><b>Repeat with the updated worker</b><br>${rates(recheck.get(modelIds[model]))} · ${recheck.get(modelIds[model]).correct} / 200 right</p>` : ''}
        <dl class="ja-counts">${counts.map(([s,n]) => `<div><dt>${s}</dt><dd>${n}</dd></div>`).join('')}</dl>
        ${changes ? '<p>' + changes + '</p>' : ''}
        ${count(r.missed_as_authentic) ? `<p>Of the ${100-r.caught} AI images missed, ${r.missed_as_authentic} were assigned the authentic photo rule.</p>` : ''}
        ${details('Read the exact instructions', input)}
        <details><summary>Request and label checks</summary><dl class="ja-facts">
          ${facts.map(([k,v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>
          <p>Each input was matched to its source label and prepared image hash. The labels come from the dataset. Images and individual votes stay private. The protected benchmark stayed closed.</p>
        </details>`;
    }
    function draw() {
      const model = reader.value;
      rows.innerHTML = '<div class="ja-cols"><span>Prompt</span><span>Recall</span><span>FPR</span></div>' +
        primary.map(key => {
          const r = byKey.get(model + key);
          return `<button type="button" class="ja-cols" data-choice="${key}"><span>${labels[key]}</span>
            <span style="--pct:${r.caught}%">${r.caught}%</span><span style="--pct:${r.false_alarms}%">${r.false_alarms}%</span></button>`;
        }).join('');
      q('#judgeOther').hidden = !!model;
      extra.innerHTML = '<option value="">Choose a check</option>' + keys(model).filter(k => !primary.includes(k))
        .map(k => `<option value="${k}">${labels[k]}</option>`).join('');
      select('plain');
    }
    rows.addEventListener('click', e => {
      const b = e.target.closest('button[data-choice]');
      if (b) select(b.dataset.choice);
    });
    extra.addEventListener('change', () => select(extra.value || 'plain'));
    reader.addEventListener('change', draw);
    draw();
  }
  async function start() {
    const pane = document.getElementById('lab-prompt');
    if (!pane || document.getElementById('judgeAudit')) return;
    const host = document.createElement('section');
    host.id = 'judgeAudit';
    host.setAttribute('aria-label','Judge instructions');
    host.innerHTML = `<div id="judgeCurrent">Loading judge instructions…</div>
      <details id="judgeEarlier"><summary>${demo === 'mnist' ? 'Prompt of the earlier digit runs' : 'Earlier prompt checks · December 21, 2026'}</summary><div></div></details>`;
    pane.prepend(host);
    const now = host.querySelector('#judgeCurrent'), earlier = host.querySelector('#judgeEarlier');
    const study = load(demo === 'mnist' ? 'digit-expanded' : 'cold-expanded').then(data => current(now, data))
      .catch(() => { now.textContent = 'The current judge instructions could not be verified.'; });
    try {
      const [t, d] = await Promise.all([load('judge-prompts'), demo === 'genai' && load('luna-audit')]);
      render(earlier.lastElementChild, t, d);
    } catch {
      earlier.lastElementChild.textContent = 'The earlier prompt checks could not be verified. The policy browser is still available below.';
    }
    await study;
    host.dataset.ready = 'true';
  }
  window.addEventListener('rush:judge-ready', start);
})();
