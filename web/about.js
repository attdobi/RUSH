// Public explainer. All examples are constructed, with no API calls or run mutations.
(() => {
  const host = document.querySelector('#aboutContent');
  if (!host) return;
  const digits = window.rushActiveDemo()?.id === 'mnist';
  const catalog = window.RushCatalog;
  const steps = [
    ['Compare votes', 'Two judges disagree with the label', digits
      ? 'Two judges read this handwritten 4 as a 9. The third agrees with the reference. The disagreement comes down to a single detail. Does the top close?'
      : 'Two judges flag a portrait as AI-generated because the skin looks unusually smooth. The third agrees with the reference label, a camera photo.',
      digits ? ['9', '9', '4'] : ['AI-generated', 'AI-generated', 'Camera photo'],
      'Judge votes', 'The majority can repeat the same error.'],
    ['Verify the label', 'An expert checks the original', digits
      ? 'A reviewer examines the digit without seeing the votes. The open top and the crossbar support the original label.'
      : 'A reviewer checks the image source and policy before seeing the votes. The original file shows a camera photo with skin retouching.',
      digits ? 'Keep the label “4”' : 'Keep the label “Camera photo”',
      'Independent review', 'If the reference is wrong, publish a corrected version and repeat the comparison.'],
    ['Refine the rule', 'The drafter proposes one change',
      'The drafter uses the reviewed example to clarify the written instruction. The model weights stay fixed. A change in policy meaning needs a separate ruling.',
      digits ? 'Check for a closed loop before choosing 9 over 4.' : 'Smooth skin alone is insufficient evidence of AI generation.',
      'Proposed addition', 'Compare both prompts on the same examples. Count new errors as well as fixes.'],
    ['Check the impact', 'Does the change hold up?',
      'An edit can pass the experiment and still miss important cases. Before release, check recall and false positives on untouched examples and inspect any new failures.',
      'Awaiting policy review', 'Proposed release process', 'Ask Policy to approve the exact version and record how to roll it back.']
  ];
  const icon = d => `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="${d}"/></svg>`;
  const right = icon('M4 12h16m-6-6 6 6-6 6');
  const down = icon('M12 4v16m-6-6 6 6 6-6');
  const external = icon('M6 18 18 6M7 6h11v11');
  const stepIcons = [
    'M4 19v-6m5 6V5m5 14V9m5 10V3',
    'M16 10a6 6 0 1 1-12 0 6 6 0 0 1 12 0zm-2 4 6 6M7.5 10l1.6 1.6 3-3',
    'M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M18 3a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4Z',
    'M21 12a9 9 0 1 1-5-8M8 11l4 4L22 5'
  ];
  host.innerHTML = `
    <div class="intro-spread">
      <div class="intro-copy">
        <p class="overline">AI judge optimization</p>
        <h1>How AI judges learn<br>from human feedback<span>.</span></h1>
        <p class="intro-text">RUSH finds where AI judges disagree with experts, then tests whether clearer instructions reduce errors.</p>
        <div class="intro-actions">
          <a class="demo-action" href="https://judge-learning-loop.adobi.chatgpt.site/" target="_blank" rel="noopener noreferrer" aria-label="Watch a Judge Learn, interactive demo on ChatGPT, opens a new tab">
            <svg aria-hidden="true" viewBox="0 0 20 20" width="15" height="15"><path d="M4 2.8a1 1 0 0 1 1.5-.9l12 7.2a1 1 0 0 1 0 1.8l-12 7.2a1 1 0 0 1-1.5-.9z" fill="currentColor"/></svg>
            Watch a Judge Learn ${external}
          </a>
          <a href="#loop">Configure a run ${right}</a>
        </div>
      </div>
      <figure data-loop-hero></figure>
    </div>
    <section class="demo-showcase" aria-labelledby="demos-title">
      <div class="demo-showcase-head"><h2 id="demos-title">See the loop in motion</h2><p>Two interactive demos. Each opens in a new tab.</p></div>
      <div class="demo-cards">
        <a class="demo-card demo-card--judge" href="https://judge-learning-loop.adobi.chatgpt.site/" target="_blank" rel="noopener noreferrer">
          <span class="demo-art" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
          <span class="demo-kicker">Hosted on ChatGPT · lo-fi soundtrack</span>
          <strong>Watch a Judge Learn</strong>
          <span class="demo-blurb">Start with zero labels. Chi bots probe for misses, the Judge learns from each review, and every release has to clear its gates.</span>
          <span class="demo-go">Open the demo <span aria-hidden="true">↗</span></span>
        </a>
        <a class="demo-card demo-card--loops" href="https://claude.ai/artifact/7rfguC8PfLhy8AcYRgSSrZ" target="_blank" rel="noopener noreferrer">
          <span class="demo-art" aria-hidden="true"><i></i><i></i></span>
          <span class="demo-kicker">Hosted on Claude</span>
          <strong>Active learning loops</strong>
          <span class="demo-blurb">A toy model of a Red-Teaming agent and a Judge agent that learn together from the same human labels.</span>
          <span class="demo-go">Open the demo <span aria-hidden="true">↗</span></span>
        </a>
      </div>
    </section>
    <nav class="about-jumps" aria-label="On this page">
      <a href="#about-example">${icon('M18 5a8 8 0 1 0 2 10M18 2v5h-5')}Review loop ${down}</a>
      <a href="#about-prices">${icon('M12 2v20m5-15H9a2.5 2.5 0 0 0 0 5h6a2.5 2.5 0 0 1 0 5H7')}Model costs ${down}</a>
      <a href="#about-details">${icon('M12 6C9 4 6 4 2 5v14q5-2 10 0 5-2 10 0V5q-6-1.5-10 1v13')}Technical reference ${down}</a>
    </nav>
    <section class="topic" id="about-example">
      <div class="topic-head"><h2>The review loop</h2>
        <span class="context-note">${icon(digits ? 'M9 3 5 21M19 3l-4 18M3 9h18M2 15h18' : 'M3 4h18v16H3zM3 17l5-5 4 4 4-5 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0')} ${digits ? 'MNIST digits' : 'GenAI images'} <i></i> Illustrative example</span></div>
      <div class="walkthrough">
        <div class="stages" role="group" aria-label="Review stage">
          ${steps.map(([title], i) => `<button type="button" data-step="${i}" aria-controls="case-body">${icon(stepIcons[i])}<span>${title}</span></button>`).join('')}
        </div>
        <div id="case-body" aria-live="polite" aria-atomic="true"></div>
        <div class="case-actions">
          <button type="button" id="next-stage">Next step ${right}</button>
          <span id="step-count"></span>
        </div>
      </div>
    </section>
    <section class="topic" id="about-prices">
      <div class="topic-head"><h2>Model costs</h2><span class="context-note">USD · Rates as of ${catalog.version}</span></div>
      <p>Compare one call per judge per item. Include image tokens in the input and reasoning tokens in the output. Changing these estimates never starts a run.</p>
      <div class="cost-controls">
        <label>Input tokens per call<input type="number" id="input-size" min="1" max="32000" required value="${catalog.inputTokens}"></label>
        <label>Output tokens per call<input type="number" id="output-size" min="1" max="8000" required value="450"></label>
        <label>Calls<input type="number" id="volume" min="1" max="1000000000" required value="1000"></label>
        <label>Show<select id="selection"><option value="panel">Current picks</option><option value="default">Default · 3</option><option value="extended">Extended · 5</option><option value="frontier">Frontier · 3</option><option value="all">All models</option><option value="local">Local</option><option value="hosted">Hosted</option></select></label>
        <button type="button" id="cost-reset">Reset</button>
      </div>
      <div class="price-summary" aria-live="polite" id="panel-cost"></div>
      <div class="price-scroll" tabindex="0" role="region" aria-label="Model prices">
        <table class="prices"><thead><tr><th>Judge</th><th>Input / 1M</th><th>Output / 1M</th><th id="estimate-label">Estimate</th></tr></thead><tbody></tbody></table>
      </div>
      <p id="price-status" role="status"></p>
      <p class="rates-note">Standard rates exclude cache adjustments, discounts, retries, drafting and review. Run estimates vary by reasoning effort. ${catalog.version < '2027-01-01' ? 'Gemini 3.6 and 3.8 Flash rates double on January 1, 2027.' : ''}</p>
      <div class="sources">Provider rates
        <a href="https://developers.openai.com/api/docs/pricing/">OpenAI ↗</a>
        <a href="https://platform.claude.com/docs/en/about-claude/pricing">Anthropic ↗</a>
        <a href="https://aistudio.google.com/docs/pricing">Google ↗</a>
      </div>
      <details class="hardware"><summary>Local model setup for two RTX 3090s</summary>
        <p>Try <a href="https://lmstudio.ai/models/qwen3.8">Qwen3.8 27B</a> on one card and keep Gemma 4 26B A4B QAT on the other. Compare against Qwen2.5 VL 7B with identical policy text. Try <a href="https://lmstudio.ai/models/qwen4">Qwen4 35B A3B</a> separately across both cards. Check peak memory, latency, invalid replies, recall and false positives before switching. These are benchmark candidates.</p>
      </details>
    </section>
    <section class="topic" id="about-details">
      <div class="topic-head"><h2>Technical reference</h2></div>
      <p>RUSH stands for Reinforcement learning Using SME feedback and High-reasoning models. Subject matter experts (SMEs) review evidence. The optimizer edits written instructions while the model weights stay fixed.</p>
      ${window.rushReference}
    </section>
    <div class="end-links"><a href="#about">Back to top ↑</a><a href="#loop">Configure a run ${right}</a></div>`;

  let current = 0;
  const next = host.querySelector('#next-stage');
  const buttons = [...host.querySelectorAll('[data-step]')];
  function selectStep(index) {
    current = index;
    buttons.forEach((b,i) => b.setAttribute('aria-pressed', String(i === index)));
    const [,title,copy,decision,kind,caveat] = steps[index];
    const body = host.querySelector('#case-body');
    const detail = index === 0
      ? `<div class="votes">${decision.map((vote,i) => `<div><span class="judge-icon">${icon('M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3')}</span>Judge ${'ABC'[i]} <b class="${i === 2 ? 'agree' : ''}">${vote}</b></div>`).join('')}</div>`
      : `<div class="decision"><small>${kind}</small><strong>${index === 2 ? '+ ' : ''}${decision}</strong><p>${caveat}</p></div>`;
    body.innerHTML = `
      <div><h3>${title}</h3><p>${copy}</p></div>
      <div class="evidence stage-${index}">${detail}</div>`;
    next.innerHTML = index === steps.length-1 ? 'Start over ' + icon('M5 7a8 8 0 1 1-1 8M5 3v5h5') : 'Next step ' + right;
    host.querySelector('#step-count').textContent = 'Step ' + (current + 1) + ' of ' + steps.length;
  }
  buttons.forEach((b,i) => b.addEventListener('click', () => selectStep(i)));
  next.addEventListener('click', () => selectStep((current+1)%steps.length));
  selectStep(0);
  // The hero animation doubles as a way into the walkthrough.
  window.rushLoopHero?.mount(host.querySelector('[data-loop-hero]'));
  host.addEventListener('loopstation', event => {
    selectStep(event.detail.index);
    host.querySelector('#about-example').scrollIntoView({block: 'start'});
  });

  // Include the default judges plus the current alternatives for recurring comparisons.
  const comparison = new Set([
    ...catalog.panels.default,
    'openai/gpt-6.1-terra-low', 'openai/gpt-6.2-sol-medium', 'openai/gpt-6.3-astra-medium',
    'anthropic/claude-sonnet-5-5-medium', 'anthropic/claude-opus-5-5-medium', 'anthropic/claude-fable-5-2-high',
    'google/gemini-helium-low', 'google/gemini-4-neon-medium', 'google/gemini-4-carbon-medium'
  ]);
  const controls = [...host.querySelectorAll('.cost-controls input')];
  const choice = host.querySelector('#selection');
  const money = new Intl.NumberFormat('en-US', {style:'currency',currency:'USD',maximumFractionDigits:4});
  function renderCosts() {
    const rows = host.querySelector('.prices tbody');
    const status = host.querySelector('#price-status');
    rows.replaceChildren();
    const summary = host.querySelector('#panel-cost');
    summary.replaceChildren();
    if (controls.some(c => !c.validity.valid)) {
      status.textContent = 'Use whole numbers. Input accepts 1 to 32,000 tokens, output 1 to 8,000 and calls 1 to 1 billion.';
      return;
    }
    const [input,output,count] = controls.map(c => c.valueAsNumber);
    const preset = catalog.panels[choice.value];
    const active = preset || catalog.panels.default;
    if (preset || choice.value === 'panel') {
      const label = {extended:'Extended', frontier:'Frontier'}[choice.value] || 'Default';
      const total = active.reduce((sum,id) => sum + catalog.estimate(id,input,output)*count/1000, 0);
      summary.innerHTML = `<span>${label} panel · ${active.length} judges × ${count.toLocaleString('en-US')} ${count === 1 ? 'item' : 'items'}</span><strong>${money.format(total)}</strong>`;
    }
    const models = catalog.models.map(({id}) => ({
      id, local: id.startsWith('local/'), rate: catalog.ratesFor(id,input), cost: catalog.estimate(id,input,output)
    })).filter(({id,local}) => preset ? preset.includes(id) : choice.value === 'all' || (choice.value === 'panel' ? comparison.has(id) :
      (choice.value === 'local') === local));
    const rank = id => choice.value === 'panel' && active.includes(id) ? 0 : 1;
    models.sort((a,b) => rank(a.id)-rank(b.id) || a.local-b.local || a.cost-b.cost || a.id.localeCompare(b.id));
    host.querySelector('#estimate-label').textContent = 'Cost for ' + count.toLocaleString('en-US') + (count === 1 ? ' call' : ' calls');
    for (const {id,local,rate,cost} of models) {
      const row = rows.insertRow();
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = catalog.displayName(id);
      if (rank(id) === 0) {
        const badge = document.createElement('span');
        badge.className = 'default-badge';
        badge.textContent = 'Default';
        label.append(badge);
      }
      const identifier = document.createElement('code');
      identifier.textContent = id;
      label.append(identifier);
      row.append(label);
      if (local || !rate || cost === null) {
        const cell = row.insertCell();
        cell.colSpan = 3;
        cell.textContent = local ? 'No API fee · hardware and power excluded' : 'Rate unavailable';
      } else {
        for (const value of [rate.input,rate.output,cost*count/1000]) row.insertCell().textContent =
          value > 0 && value < 0.0001 ? '< $0.0001' : money.format(value);
      }
    }
    status.textContent = models.length + ' judge options at ' + output.toLocaleString('en-US') + ' output tokens each.';
  }
  controls.forEach(c=>c.addEventListener('input',renderCosts));
  choice.addEventListener('change', () => {
    renderCosts();
    host.querySelector('.price-scroll').scrollTop = 0;
  });
  host.querySelector('#cost-reset').addEventListener('click',()=>{
    controls.forEach(c=>{ c.value=c.defaultValue; });
    choice.selectedIndex=0;
    host.querySelector('.price-scroll').scrollTop = 0;
    renderCosts();
  });
  renderCosts();
  function showSection() {
    if (!location.hash.startsWith('#about-')) return;
    const section = document.getElementById(location.hash.slice(1));
    if (!section || !host.contains(section)) return;
    const details = section.closest('details');
    if (details) details.open = true;
    section.scrollIntoView({block:'start'});
  }
  window.addEventListener('hashchange',showSection);
  showSection();
})();
