// Public explainer. All examples are constructed, with no API calls or run mutations.
(() => {
  const host = document.querySelector('#aboutContent');
  if (!host) return;
  const digits = window.rushActiveDemo()?.id === 'mnist';
  const catalog = window.RushCatalog;
  const steps = [
    ['Compare votes', 'The panel splits two to one', digits
      ? 'Two judges read a handwritten 4 as a 9. The third agrees with the reference. They disagree about whether the shape at the top closes.'
      : 'Two judges flag a portrait as AI generated. A third agrees with the reference label, a camera photo. Both flags cite unusually smooth skin.',
      digits ? '9   /   9   /   4' : 'Generated   /   Generated   /   Photo',
      'Model votes', 'A majority can repeat the same mistake.'],
    ['Review the label', 'Check the reference first', digits
      ? 'A reviewer checks the digit before seeing prior labels and votes. The open top and clear crossbar support the original 4.'
      : 'A reviewer checks the source and the policy before seeing prior labels and votes. The evidence supports a retouched camera photo.',
      digits ? 'Keep the reference label 4' : 'Keep the photo label',
      'Independent review', 'If the label is wrong, publish a corrected Golden Set version and rerun.'],
    ['Test a rule', 'Change one instruction', 'The drafter proposes a clarification. Compare the current and proposed prompts on the same cases. Inspect new misses as well as fixes.',
      digits ? '+ Check for a closed loop before choosing 9 over 4.' : '+ Smooth skin alone is insufficient evidence of generation.',
      'Proposed addition', 'A change in policy meaning needs a separate ruling.'],
    ['Approve release', 'Look for regressions', 'The demo can accept an experimental edit. For production, evaluate on untouched cases, check recall and false positives, then ask Policy to sign the exact version. Record a rollback target.',
      'Awaiting Policy review', 'Proposed production process', 'Passing a metric gate alone cannot authorize deployment.']
  ];
  const arrow = '<span aria-hidden="true">→</span>';
  host.innerHTML = `
    <div class="intro-spread">
      <div>
        <p class="overline">About RUSH</p>
        <h1>How RUSH learns<br>from disagreement</h1>
        <p class="intro-text">When AI judges disagree with a human label, either side could be right. RUSH helps experts check the evidence and test a clearer rule.</p>
        <div class="intro-actions">
          <a class="demo-action" href="https://judge-learning-loop.adobi.chatgpt.site/" target="_blank" rel="noopener noreferrer" aria-label="Watch a Judge Learn, interactive demo on ChatGPT, opens a new tab">
            <svg aria-hidden="true" viewBox="0 0 20 20" width="18" height="18"><path d="M4 2.8a1 1 0 0 1 1.5-.9l12 7.2a1 1 0 0 1 0 1.8l-12 7.2a1 1 0 0 1-1.5-.9z" fill="currentColor"/></svg>
            Watch a Judge Learn <span aria-hidden="true">↗</span>
          </a>
          <a href="#about-example">Follow a decision <span aria-hidden="true">↓</span></a>
        </div>
        <p class="demo-credit">Interactive demo hosted on ChatGPT</p>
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
    <nav class="about-jumps" aria-label="Explore RUSH"><a href="#loop">Run a test →</a><a href="#about-prices">Model costs ↓</a><a href="#about-details">Reference ↓</a></nav>
    <section class="topic" id="about-example">
      <div class="topic-head"><h2>Inside the review loop</h2>
        <span class="context-note">Illustration · ${digits ? 'MNIST digits' : 'GenAI images'}</span></div>
      <div class="walkthrough">
        <div class="stages" role="group" aria-label="Review stage">
          ${steps.map(([title], i) => `<button type="button" data-step="${i}" aria-controls="case-body"><span>0${i+1}</span>${title}</button>`).join('')}
        </div>
        <div id="case-body" aria-live="polite" aria-atomic="true"></div>
        <div class="case-actions"><a class="text-link" href="#loop">Open run settings ↗</a>
          <button type="button" id="next-stage">Next step ${arrow}</button></div>
      </div>
    </section>
    <section class="topic" id="about-prices">
      <div class="topic-head"><h2>Model costs</h2><span class="context-note">USD · Rate table ${catalog.version}</span></div>
      <p>Compare one uncached judge call per item at the same token budget. Include image tokens in input and billed reasoning in output. Changing these estimates never starts a run.</p>
      <div class="cost-controls">
        <label>Input tokens per call<input type="number" id="input-size" min="1" max="32000" required value="${catalog.inputTokens}"></label>
        <label>Output tokens per call<input type="number" id="output-size" min="1" max="8000" required value="450"></label>
        <label>Calls<input type="number" id="volume" min="1" max="1000000000" required value="1000"></label>
        <label>Show<select id="selection"><option value="panel">Sample comparison</option><option value="all">All judge options</option><option value="local">Local models</option><option value="hosted">Hosted models</option></select></label>
        <button type="button" id="cost-reset">Reset</button>
      </div>
      <div class="price-scroll" tabindex="0" role="region" aria-label="Model prices">
        <table class="prices"><thead><tr><th>Judge</th><th>Input / 1M</th><th>Output / 1M</th><th id="estimate-label">Estimate</th></tr></thead><tbody></tbody></table>
      </div>
      <p id="price-status" role="status"></p>
      <p class="rates-note">Standard API rates exclude caching, batch discounts, retries, drafting, review and infrastructure. The run form uses separate output budgets by reasoning level. Gemini 3.6 Flash has a scheduled rate change on 1 January 2027. Verify before a live run.</p>
      <div class="sources">Provider rates
        <a href="https://developers.openai.com/api/docs/pricing/">OpenAI ↗</a>
        <a href="https://platform.claude.com/docs/en/about-claude/pricing">Anthropic ↗</a>
        <a href="https://aistudio.google.com/docs/pricing">Google ↗</a>
      </div>
      <aside><h3>Testing on two RTX 3090s</h3>
        <p>Try <a href="https://lmstudio.ai/models/qwen3.8">Qwen3.8 27B</a> on one card and keep Gemma 4 26B A4B QAT on the other. Compare against Qwen2.5 VL 7B with identical policy text. Try <a href="https://lmstudio.ai/models/qwen4">Qwen4 35B A3B</a> separately across both cards. Check peak memory, latency, invalid replies, recall and false positives before switching. These are benchmark candidates.</p>
      </aside>
    </section>
    <section class="topic" id="about-details">
      <div class="topic-head"><h2>Technical reference</h2></div>
      <p>RUSH stands for Reinforcement learning Using SME feedback and High-reasoning models. Subject matter experts (SMEs) review evidence. The optimizer edits written instructions while the model weights stay fixed.</p>
      ${window.rushReference}
    </section>
    <div class="end-links"><a href="#about">Back to top ↑</a><a href="#loop">Run the loop ${arrow}</a></div>`;

  let current = 0;
  const next = host.querySelector('#next-stage');
  const buttons = [...host.querySelectorAll('[data-step]')];
  function selectStep(index) {
    current = index;
    buttons.forEach((b,i) => b.setAttribute('aria-pressed', String(i === index)));
    const [,title,copy,decision,kind,caveat] = steps[index];
    host.querySelector('#case-body').innerHTML = `
      <div><h3>${title}</h3><p>${copy}</p></div>
      <div class="evidence stage-${index}"><small>${kind}</small><strong>${decision}</strong><p>${caveat}</p></div>`;
    next.innerHTML = index === steps.length-1 ? 'Start over <span aria-hidden="true">↻</span>' : 'Next step ' + arrow;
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

  const comparison = new Set(['openai/gpt-6-luna-low', 'anthropic/claude-haiku-5-5-low',
    'google/gemini-3.5-flash-lite', 'google/gemini-3.6-flash', 'openai/gpt-5.4-mini-low',
    'openai/gpt-5.5-low','local/qwen3.8-27b','local/gemma-4-26b-a4b-qat']);
  const controls = [...host.querySelectorAll('.cost-controls input')];
  const choice = host.querySelector('#selection');
  const money = new Intl.NumberFormat('en-US', {style:'currency',currency:'USD',maximumFractionDigits:4});
  function renderCosts() {
    const rows = host.querySelector('.prices tbody');
    const status = host.querySelector('#price-status');
    rows.replaceChildren();
    if (controls.some(c => !c.validity.valid)) {
      status.textContent = 'Use whole numbers. Input accepts 1 to 32,000 tokens, output 1 to 8,000 and calls 1 to 1 billion.';
      return;
    }
    const [input,output,count] = controls.map(c => c.valueAsNumber);
    const models = catalog.models.map(({id}) => ({
      id, local: id.startsWith('local/'), rate: catalog.ratesFor(id,input), cost: catalog.estimate(id,input,output)
    })).filter(({id,local}) => choice.value === 'all' || (choice.value === 'panel' ? comparison.has(id) :
      (choice.value === 'local') === local));
    models.sort((a,b) => a.local-b.local || a.cost-b.cost || a.id.localeCompare(b.id));
    host.querySelector('#estimate-label').textContent = 'Cost for ' + count.toLocaleString('en-US') + (count === 1 ? ' call' : ' calls');
    for (const {id,local,rate,cost} of models) {
      const row = rows.insertRow();
      const label = document.createElement('th');
      label.scope = 'row';
      label.textContent = id;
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
    status.textContent = models.length + ' judge options. Estimates use the same input and output counts for every row.';
  }
  controls.forEach(c=>c.addEventListener('input',renderCosts));
  choice.addEventListener('change',renderCosts);
  host.querySelector('#cost-reset').addEventListener('click',()=>{
    controls.forEach(c=>{ c.value=c.defaultValue; });
    choice.selectedIndex=0;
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
