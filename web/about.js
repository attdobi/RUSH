// Public explainer, with no API calls or run mutations. Its examples are constructed, except the digit that
// is read with the graph and with the tree: that one is recorded (graph-or-tree.js).
(() => {
  const host = document.querySelector('#aboutContent');
  if (!host) return;
  const digits = window.rushActiveDemo()?.id === 'mnist';
  const catalog = window.RushCatalog;
  // One constructed case moves through the four stages. Each step holds the stage name,
  // a heading, the explanation, the outcome, the outcome's label and a caveat.
  const reference = digits ? '4' : 'Camera photo';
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
  const left = icon('M20 12H4m6-6-6 6 6 6');
  const down = icon('M12 4v16m-6-6 6 6 6-6');
  const external = icon('M6 18 18 6M7 6h11v11');
  const again = icon('M5 7a8 8 0 1 1-1 8M5 3v5h5');
  const tick = icon('m5 12.5 4.5 4.5L19 7.5');
  const note = icon('M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zm0-10v5.5m0-9v.5');
  const stepIcons = [
    'M4 19v-6m5 6V5m5 14V9m5 10V3',
    'M16 10a6 6 0 1 1-12 0 6 6 0 0 1 12 0zm-2 4 6 6M7.5 10l1.6 1.6 3-3',
    'M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M18 3a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4Z',
    'M21 12a9 9 0 1 1-5-8M8 11l4 4L22 5'
  ];
  const datasetIcon = icon(digits ? 'M9 3 5 21M19 3l-4 18M3 9h18M2 15h18' : 'M3 4h18v16H3zM3 17l5-5 4 4 4-5 5 6M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0');
  const number = i => String(i + 1).padStart(2, '0');
  const head = (kicker, title, note, id) => `
      <div class="topic-head" data-reveal>
        <div><p class="overline">${kicker}</p><h2${id ? ` id="${id}"` : ''}>${title}</h2></div>
        ${note}
      </div>`;

  // The evidence panel is one case file with an entry per stage: finished stages keep a
  // short record, the current stage is open and later stages wait. The caveat of the
  // current stage sits with the explanation beside the file.
  const voteChip = (vote, i) => `<b class="ui-chip ${i === 2 ? 'ui-chip--good' : 'ui-chip--cool'}">${i === 2 ? tick : ''}${vote}<span class="ov-sr">, ${i === 2 ? 'matches' : 'differs from'} the reference label</span></b>`;
  function caseEntry(i, index) {
    const [, , , outcome, kind] = steps[i];
    const open = i === index;
    const state = open ? 'is-current' : i < index ? 'is-done' : 'is-waiting';
    let value;
    if (i > index) {
      value = '';
    } else if (i === 0) {
      value = open
        ? `<ul class="votes">${outcome.map((vote, j) => `<li><span class="judge-icon" aria-hidden="true">${'ABC'[j]}</span><span class="judge-name">Judge ${'ABC'[j]}</span>${voteChip(vote, j)}</li>`).join('')}</ul>`
        : `<span class="vote-strip">${outcome.map(voteChip).join('')}</span>`;
    } else if (i === 1) {
      value = `<strong class="ruling">${tick}<span>${outcome}</span></strong>`;
    } else if (i === 2) {
      value = `<strong class="addition"><span aria-hidden="true">+</span><span>${outcome}</span></strong>`;
    } else {
      value = `<strong class="ui-chip ui-chip--warm ui-chip--dot pending">${outcome}</strong>`;
    }
    return `<li class="case-entry ${state}" data-stage="${i + 1}">
        <span class="entry-mark" aria-hidden="true">${icon(stepIcons[i])}</span>
        <div><small>${kind}</small>${value}</div>
      </li>`;
  }
  function casePanel(index) {
    const [title, heading, copy, , , caveat] = steps[index];
    return `
      <div class="case-copy" data-stage="${index + 1}">
        <p class="case-kicker"><span aria-hidden="true">${number(index)}</span>${title}</p>
        <h3>${heading}</h3>
        <p class="case-text">${copy}</p>
        <p class="case-note">${note}<span>${caveat}</span></p>
      </div>
      <div class="evidence" data-stage="${index + 1}">
        <div class="case-card">
          <div class="case-file">
            <span class="case-thumb" aria-hidden="true">${digits ? reference : datasetIcon}</span>
            <span class="case-ref"><small>Reference label</small><b>${reference}</b></span>
          </div>
          <ol class="case-entries">${steps.map((_, i) => caseEntry(i, index)).join('')}</ol>
        </div>
      </div>`;
  }

  // An illustrative thought experiment. Keep the exposure comparable across cases.
  const stove = [
    ['This stove, blue flame', 'The case it was learned from.',
      ['Pain', 'The one case it saw.', 'right'],
      ['Pain', 'Fire makes heat, and the hand is close.', 'right']],
    ['The neighbor’s stove', 'A different stove with the same flame.',
      ['Not sure', 'Another stove: it needs its own test.', 'test'],
      ['Pain', 'The hand is still close to a hot flame.', 'right']],
    ['Same flame, hand turned', 'The palm faces the other way.',
      ['Not sure', 'A turned hand: it needs its own test.', 'test'],
      ['Pain', 'The back of the hand is still exposed.', 'right']],
    ['A red campfire', 'A different flame, still close enough to feel the heat.',
      ['No pain', 'Red is not a blue ring, so it misses a real burn.', 'miss'],
      ['Pain', 'The campfire also transfers heat to the hand.', 'right']],
    ['A blue ring, gas off', 'The same ring, cold.',
      ['Pain', 'It sees a blue ring: a false alarm.', 'false'],
      ['No pain', 'This ring is cold.', 'right']]
  ];
  const STOVE_KIND = { right: 'Right', test: 'Needs a new test', miss: 'Missed', false: 'False alarm' };
  const stoveTally = (col) => {
    const kinds = stove.map((c) => c[col][2]);
    const n = (k) => kinds.filter((x) => x === k).length;
    const parts = [`${n('right')} of ${stove.length} right`];
    if (n('test')) parts.push(`${n('test')} new tests`);
    if (n('miss')) parts.push(`${n('miss')} missed`);
    if (n('false')) parts.push(`${n('false')} false alarm`);
    return parts.join(' · ');
  };
  const stoveAnswer = (i, col) => {
    const [word, why, kind] = stove[i][col];
    return `<p class="stove-verdict is-${kind}"><b>${word}</b><small>${STOVE_KIND[kind]}</small></p><p class="stove-why">${why}</p>`;
  };

  // The two datasets as drawn samples: digits the way MNIST has them, and two photos beside one that
  // a model made. The card of the dataset on show is marked (app.js, applyDemoChrome).
  const tile = (inside, kind) => `<svg class="data-tile is-${kind}" viewBox="0 0 28 28">${inside}</svg>`;
  const DATASETS = [
    ['genai', 'GenAI images', 'Is this image AI-generated, or a real photo?', [
      ['<circle class="sun" cx="20" cy="8" r="2.6"/><path class="far" d="M0 21 8 11l6 7 4-4 10 9v5H0z"/><path class="near" d="M0 25l9-5 8 4 11-3v7H0z"/>', 'photo'],
      ['<circle class="face" cx="14" cy="11.5" r="4.6"/><path class="near" d="M4.5 28c.6-6.4 4.6-9.5 9.5-9.5s8.9 3.1 9.5 9.5z"/>', 'photo'],
      ['<path class="spark" d="M13 5.5l1.9 5.1 5.1 1.9-5.1 1.9L13 19.5l-1.9-5.1L6 12.5l5.1-1.9zM20.5 16.5l1 2.5 2.5 1-2.5 1-1 2.5-1-2.5-2.5-1 2.5-1z"/>', 'made']]],
    ['mnist', 'MNIST digits', 'Which handwritten digit is this, 0 to 9?', [
      ['<path d="M9.5 5.5C9 10 8 13 7.5 15.5c4 .4 8.5-.2 12.5-.8M17.5 7c-.6 5.5-1.5 10.5-1.8 16"/>', 'digit'],
      ['<path d="M18.5 9.5c-1-3.2-8-3.6-8.8.4-.6 3.4 5.3 4.6 8.3 1.1.9-1 .7-1.8.5-1.5-.3 5-1.3 9.5-3 13.8"/>', 'digit'],
      ['<path d="M7.5 7.5c4 .5 8.5-.4 12.5-.7-2.7 5-5.7 10-7.3 16.2"/>', 'digit']]]
  ];
  const datasetCards = DATASETS.map(([id, name, question, tiles]) => `
          <button type="button" class="data-card" data-demo-id="${id}" aria-pressed="${id === window.rushActiveDemo()?.id && !window.rushActiveDemo().task}">
            <span class="data-tiles" aria-hidden="true">${tiles.map((one) => tile(...one)).join('')}</span>
            <span class="data-words"><strong>${name}</strong><span>${question}</span>
              <em class="is-open">${tick}Showing now</em><em class="is-other">Switch to ${name} ${right}</em></span>
          </button>`).join('');

  host.innerHTML = `
    <div class="intro-spread">
      <p class="intro-name"><span><b>R</b>ules <b>U</b>pdated by <b>S</b>tudying <b>H</b>ard cases</span></p>
      <div class="intro-copy">
        <p class="intro-chip"><i aria-hidden="true"></i>AI judge optimization</p>
        <h1>How AI judges learn <br>from <em>human feedback</em></h1>
        <p class="intro-text">RUSH finds where AI judges disagree with experts, then tests whether clearer instructions reduce errors.</p>
        <div class="intro-data" role="group" aria-labelledby="introData">
          <h2 id="introData">Two datasets to explore</h2>${datasetCards}
        </div>
        <p class="intro-standing" id="introStanding"></p>
        <div class="intro-actions">
          <a class="ui-btn ui-btn--primary intro-main" href="#lab">Open Prompt lab ${right}</a>
          <a class="ui-btn intro-findings" href="#findings">What we found ${right}</a>
          <a class="demo-action ui-btn" href="https://judge-learning-loop.adobi.chatgpt.site/" target="_blank" rel="noopener noreferrer" aria-label="Watch a Judge Learn, interactive demo on ChatGPT, opens a new tab">
            <svg aria-hidden="true" viewBox="0 0 20 20" width="15" height="15"><path d="M4 2.8a1 1 0 0 1 1.5-.9l12 7.2a1 1 0 0 1 0 1.8l-12 7.2a1 1 0 0 1-1.5-.9z" fill="currentColor"/></svg>
            Watch a Judge Learn ${external}
          </a>
        </div>
        <p class="intro-also">or <a href="#loop">configure a run ${right}</a></p>
      </div>
      <figure data-loop-hero></figure>
    </div>
    <section class="intro-experiments" id="introExperiments" aria-label="The two experiments" hidden></section>
    <nav class="about-jumps" aria-label="On this page">
      <span class="ui-kicker" aria-hidden="true">On this page</span>
      <a href="#about-rules">${icon('M12 3c3 4 5 6 5 9a5 5 0 0 1-10 0c0-2 1-3 2-4 0 2 1 3 2 3 0-3-1-5 1-8Z')}The core idea ${down}</a>
      <a href="#about-graph-tree">${icon('M12 5v5m0 0H6v4m6-4h6v4M12 5m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M6 16m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0m12 0m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0')}Graph or tree ${down}</a>
      <a href="#about-example">${icon('M18 5a8 8 0 1 0 2 10M18 2v5h-5')}Review loop ${down}</a>
      <a href="#about-prices">${icon('M12 2v20m5-15H9a2.5 2.5 0 0 0 0 5h6a2.5 2.5 0 0 1 0 5H7')}Model costs ${down}</a>
      <a href="#about-details">${icon('M12 6C9 4 6 4 2 5v14q5-2 10 0 5-2 10 0V5q-6-1.5-10 1v13')}Technical reference ${down}</a>
    </nav>
    <section class="topic" id="about-rules" aria-labelledby="rules-title">
      ${head('The core idea', 'How a rule <em>generalizes</em>', '', 'rules-title')}
      <p class="topic-lede" data-reveal>Can a clearer policy help different people and AI models make better decisions? A useful edit defines a boundary, resolves an ambiguity or covers a case the policy missed. We test each reader separately because a group score can hide who improved and who lost ground.</p>
      <p class="topic-lede" data-reveal>Imagine feeling pain near a blue gas flame. Was the blue ring the clue? Knowing that a flame transfers heat lets you predict what happens at a neighbor’s stove or a campfire. Try the five scenarios below and compare the two explanations.</p>
      <div class="stove" data-reveal>
        <div class="stove-cases" role="group" aria-label="Where the hand goes">
          ${stove.map(([name], i) => `<button type="button" class="stove-case" data-stove="${i}" aria-pressed="${i === 0}">${name}</button>`).join('')}
        </div>
        <p class="stove-case-note" id="stoveCaseNote">${stove[0][1]}</p>
        <div class="stove-rules">
          <article class="stove-rule is-example">
            <p class="overline">Learned from the example</p>
            <h3>“The blue ring causes pain.”</h3>
            <div class="stove-answer" data-stove-col="2" aria-live="polite">${stoveAnswer(0, 2)}</div>
            <p class="stove-tally">Over all five: ${stoveTally(2)}</p>
          </article>
          <article class="stove-rule is-rule">
            <p class="overline">The fundamental rule</p>
            <h3>“Fire makes heat, and heat damages skin held close for too long.”</h3>
            <div class="stove-answer" data-stove-col="3" aria-live="polite">${stoveAnswer(0, 3)}</div>
            <p class="stove-tally">Over all five: ${stoveTally(3)}</p>
          </article>
        </div>
        <div class="stove-priors">
          <div><b>What we already know.</b> Prior knowledge about heat, distance and time helps us generalize from one experience. The five examples illustrate that idea. They are a thought experiment.</div>
          <div><b>Our hypothesis.</b> A knowledge graph can explain why a cue matters and when to ignore it. That may help a judge learn from fewer labels. We test this by comparing a direct question, a tree of yes or no questions and the written graph on the same images. Any of them can pick up a shortcut such as image shape.</div>
        </div>
      </div>
    </section>
    <section class="topic" id="about-graph-tree" aria-labelledby="graph-tree-title">
      ${head('Graph or tree', 'The graph is a <em>cheat sheet</em>. The tree plays <em>20 questions</em>.', '', 'graph-tree-title')}${window.rushGraphOrTree.html}
    </section>
    <section class="topic demo-showcase" aria-labelledby="demos-title">
      ${head('Hosted demos', 'See the loop in motion', '<p class="context-note">Two interactive demos. Each opens in a new tab.</p>', 'demos-title')}
      <div class="demo-cards" data-reveal>
        <a class="demo-card demo-card--judge ui-lift" href="https://judge-learning-loop.adobi.chatgpt.site/" target="_blank" rel="noopener noreferrer">
          <span class="demo-art lh-night" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
          <span class="demo-kicker">Hosted on ChatGPT · lo-fi soundtrack</span>
          <strong>Watch a Judge Learn</strong>
          <span class="demo-blurb">Start with zero labels. Chi bots probe for misses, the Judge learns from each review, and every release has to clear its gates.</span>
          <span class="demo-go">Open the demo <span aria-hidden="true">↗</span></span>
        </a>
        <a class="demo-card demo-card--loops ui-lift" href="https://claude.ai/artifact/7rfguC8PfLhy8AcYRgSSrZ" target="_blank" rel="noopener noreferrer">
          <span class="demo-art lh-night" aria-hidden="true"><i></i><i></i></span>
          <span class="demo-kicker">Hosted on Claude</span>
          <strong>Active learning loops</strong>
          <span class="demo-blurb">A toy model of a Red-Teaming agent and a Judge agent that learn together from the same human labels.</span>
          <span class="demo-go">Open the demo <span aria-hidden="true">↗</span></span>
        </a>
      </div>
    </section>
    <section class="topic" id="about-example">
      ${head('Walkthrough', 'The review loop', `<span class="context-note">${datasetIcon} ${digits ? 'MNIST digits' : 'GenAI images'} <i></i> Illustrative example</span>`)}
      <div class="walkthrough" data-reveal>
        <div class="stages" role="group" aria-label="Review stage">
          ${steps.map(([title], i) => `<button type="button" data-step="${i}" data-stage="${i + 1}" aria-controls="case-body"><span class="stage-num" aria-hidden="true">${number(i)}</span><span class="stage-name"><span class="ov-sr">Step ${i + 1}: </span>${title}</span></button>`).join('')}
        </div>
        <div id="case-body" aria-live="polite" aria-atomic="true"></div>
        <div class="case-sizer" aria-hidden="true">${steps.map((_, i) => casePanel(i)).join('')}</div>
        <div class="case-actions">
          <button type="button" class="ui-btn" id="prev-stage" aria-label="Previous step">${left}<span>Previous</span></button>
          <button type="button" class="ui-btn ui-btn--primary" id="next-stage">Next step ${right}</button>
          <span id="step-count"></span>
        </div>
      </div>
    </section>
    <section class="topic" id="about-prices">
      ${head('Cost calculator', 'Model costs', `<span class="context-note">USD · Rates as of ${catalog.version}</span>`)}
      <p class="topic-lede" data-reveal>Compare one call per judge per item. Include image tokens in the input and reasoning tokens in the output. Changing these estimates never starts a run.</p>
      <div class="calculator" data-reveal>
        <div class="cost-controls">
          <label>Input tokens per call<input class="ui-field" type="number" id="input-size" min="1" max="32000" required value="${catalog.inputTokens}"></label>
          <label>Output tokens per call<input class="ui-field" type="number" id="output-size" min="1" max="8000" required value="450"></label>
          <label>Calls<input class="ui-field" type="number" id="volume" min="1" max="1000000000" required value="1000"></label>
          <label>Show<select class="ui-field" id="selection"><option value="panel">Current picks</option><option value="default">Default · ${catalog.panels.default.length}</option><option value="extended">Extended · ${catalog.panels.extended.length}</option><option value="frontier">Frontier · ${catalog.panels.frontier.length}</option><option value="all">All models</option><option value="local">Local</option><option value="hosted">Hosted</option></select></label>
          <button type="button" class="ui-btn" id="cost-reset">Reset</button>
        </div>
        <div class="price-summary" aria-live="polite" id="panel-cost"></div>
        <div class="price-scroll" tabindex="0" role="region" aria-label="Model prices">
          <table class="prices"><thead><tr><th>Judge</th><th>Input / 1M</th><th>Output / 1M</th><th id="estimate-label">Estimate</th></tr></thead><tbody></tbody></table>
        </div>
      </div>
      <div class="cost-notes" data-reveal>
        <p id="price-status" role="status"></p>
        <p class="rates-note">Standard rates exclude cache adjustments, discounts, retries, drafting and review. Run estimates vary by reasoning effort. ${catalog.version < '2027-01-01' ? 'Gemini 3.6 and 3.8 Flash rates double on January 1, 2027.' : ''}</p>
        <div class="sources"><span class="ui-kicker">Provider rates</span>
          <a href="https://developers.openai.com/api/docs/pricing/">OpenAI ↗</a>
          <a href="https://platform.claude.com/docs/en/about-claude/pricing">Anthropic ↗</a>
          <a href="https://aistudio.google.com/docs/pricing">Google ↗</a>
        </div>
      </div>
      <details class="hardware doc-fold" data-reveal><summary><span>Local model setup for two RTX 3090s</span><small>Benchmark candidates to compare before switching</small></summary>
        <p>Try <a href="https://lmstudio.ai/models/qwen3.8">Qwen3.8 27B</a> on one card and keep Gemma 4 26B A4B QAT on the other, or put <a href="https://lmstudio.ai/models/thinkingmachines/inkling-2-mini">Inkling 2 Mini</a> there for a third model family. Compare against Qwen2.5 VL 7B with identical policy text. Try <a href="https://lmstudio.ai/models/qwen4">Qwen4 35B A3B</a> separately across both cards. Check peak memory, latency, invalid replies, recall and false positives before switching. These are benchmark candidates.</p>
      </details>
    </section>
    <section class="topic" id="about-details">
      ${head('Method', 'Technical reference', '')}
      <p class="topic-lede" data-reveal>RUSH stands for Rules Updated by Studying Hard cases. Subject matter experts (SMEs) review evidence. The optimizer edits written instructions while the model weights stay fixed.</p>
      ${window.rushReference}
    </section>
    <div class="end-links" data-reveal><a class="ui-btn ui-btn--ghost" href="#about">Back to top ↑</a><a class="ui-btn" href="#loop">Configure a run ${right}</a></div>`;

  let current = 0;
  const next = host.querySelector('#next-stage');
  const previous = host.querySelector('#prev-stage');
  const stages = host.querySelector('.stages');
  const buttons = [...host.querySelectorAll('[data-step]')];
  const body = host.querySelector('#case-body');
  function selectStep(index) {
    // The direction lets the new step slide in from the side it came from.
    body.dataset.from = index < current ? 'before' : 'after';
    current = index;
    buttons.forEach((b, i) => {
      b.setAttribute('aria-pressed', String(i === index));
      b.classList.toggle('is-done', i < index);
      if (i === index) b.setAttribute('aria-current', 'step');
      else b.removeAttribute('aria-current');
    });
    stages.style.setProperty('--progress', ((index + 1) / steps.length).toFixed(2));
    body.innerHTML = casePanel(index);
    next.innerHTML = index === steps.length - 1 ? 'Start over ' + again : 'Next step ' + right;
    previous.disabled = index === 0;
    host.querySelector('#step-count').textContent = 'Step ' + (current + 1) + ' of ' + steps.length;
  }
  const gentle = () => window.rushShell?.still() === false ? 'smooth' : 'auto';
  // On a phone the buttons sit below the fold of the panel. Bring its top back after a step.
  const walk = host.querySelector('.walkthrough');
  function stepFromButton(index) {
    selectStep(index);
    if (walk.getBoundingClientRect().top < 0) walk.scrollIntoView({ block: 'start', behavior: gentle() });
  }
  buttons.forEach((b, i) => b.addEventListener('click', () => selectStep(i)));
  const stoveBox = host.querySelector('.stove');
  stoveBox?.addEventListener('click', (event) => {
    const pick = event.target.closest('[data-stove]');
    if (!pick) return;
    const i = Number(pick.dataset.stove);
    stoveBox.querySelectorAll('[data-stove]').forEach((b) => b.setAttribute('aria-pressed', String(b === pick)));
    stoveBox.querySelector('#stoveCaseNote').textContent = stove[i][1];
    stoveBox.querySelectorAll('[data-stove-col]').forEach((el) => { el.innerHTML = stoveAnswer(i, Number(el.dataset.stoveCol)); });
  });
  next.addEventListener('click', () => stepFromButton((current + 1) % steps.length));
  previous.addEventListener('click', () => stepFromButton(Math.max(0, current - 1)));
  // Arrow keys move along the stages, as they would on a row of tabs.
  stages.addEventListener('keydown', event => {
    const from = buttons.indexOf(document.activeElement);
    if (from < 0 || event.altKey || event.ctrlKey || event.metaKey) return;
    const last = steps.length - 1;
    const target = { ArrowRight: from === last ? 0 : from + 1, ArrowLeft: from === 0 ? last : from - 1, Home: 0, End: last }[event.key];
    if (target === undefined) return;
    event.preventDefault();
    selectStep(target);
    buttons[target].focus();
  });
  selectStep(0);
  // The hero animation doubles as a way into the walkthrough.
  window.rushLoopHero?.mount(host.querySelector('[data-loop-hero]'));
  window.rushGraphOrTree.mount(host);
  host.addEventListener('loopstation', event => {
    selectStep(event.detail.index);
    host.querySelector('#about-example').scrollIntoView({ block: 'start', behavior: gentle() });
  });

  // Include the default judges plus the current alternatives for recurring comparisons.
  const comparison = new Set([
    ...catalog.panels.default,
    'openai/gpt-6.1-terra-low', 'openai/gpt-6.2-sol-medium', 'openai/gpt-6.3-astra-medium',
    'anthropic/claude-haiku-5-5-low', 'anthropic/claude-sonnet-5-5-medium', 'anthropic/claude-opus-5-5-medium', 'anthropic/claude-fable-5-2-high',
    'google/gemini-3.1-flash-lite', 'google/gemini-3.5-flash-lite', 'google/gemini-helium-low', 'google/gemini-4-neon-medium', 'google/gemini-4-carbon-medium'
  ]);
  const controls = [...host.querySelectorAll('.cost-controls input')];
  const choice = host.querySelector('#selection');
  const money = new Intl.NumberFormat('en-US', {style:'currency',currency:'USD',maximumFractionDigits:4});
  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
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
      summary.innerHTML = `<span class="price-summary-scope"><b>${label} panel</b><span>${active.length} judges × ${count.toLocaleString('en-US')} ${count === 1 ? 'item' : 'items'}</span></span><span class="price-summary-total"><small>Panel total</small><strong>${money.format(total)}</strong></span>`;
    }
    const models = catalog.models.map(({id}) => ({
      id, local: id.startsWith('local/'), rate: catalog.ratesFor(id,input), cost: catalog.estimate(id,input,output)
    })).filter(({id,local}) => preset ? preset.includes(id) : choice.value === 'all' || (choice.value === 'panel' ? comparison.has(id) :
      (choice.value === 'local') === local));
    const rank = id => choice.value === 'panel' && active.includes(id) ? 0 : 1;
    models.sort((a,b) => rank(a.id)-rank(b.id) || a.local-b.local || a.cost-b.cost || a.id.localeCompare(b.id));
    host.querySelector('#estimate-label').textContent = 'Cost for ' + count.toLocaleString('en-US') + (count === 1 ? ' call' : ' calls');
    // Each bar is that judge's cost as a share of the most expensive judge in view.
    const priced = ({local,rate,cost}) => !local && rate && cost !== null;
    const highest = Math.max(0, ...models.filter(priced).map(({cost}) => cost));
    for (const {id,local,rate,cost} of models) {
      const row = rows.insertRow();
      const provider = id.split('/')[0];
      row.dataset.provider = provider;
      const label = document.createElement('th');
      label.scope = 'row';
      const mark = element('span', 'provider-mark', provider[0].toUpperCase());
      mark.setAttribute('aria-hidden', 'true');
      const name = element('span', 'judge-label', catalog.displayName(id));
      if (rank(id) === 0) {
        row.classList.add('is-pick');
        name.append(element('span', 'default-badge', 'Default'));
      }
      label.append(mark, name, element('code', '', id));
      row.append(label);
      if (!priced({local,rate,cost})) {
        const cell = row.insertCell();
        cell.colSpan = 3;
        cell.textContent = local ? 'No API fee · hardware and power excluded' : 'Rate unavailable';
      } else {
        const [inputRate, outputRate, total] = [rate.input,rate.output,cost*count/1000].map(value =>
          value > 0 && value < 0.0001 ? '< $0.0001' : money.format(value));
        row.insertCell().textContent = inputRate;
        row.insertCell().textContent = outputRate;
        const cell = row.insertCell();
        cell.className = 'cost';
        const bar = element('i', 'cost-bar');
        bar.setAttribute('aria-hidden', 'true');
        bar.style.setProperty('--share', (highest > 0 ? cost / highest : 0).toFixed(4));
        cell.append(bar, element('span', 'cost-figure', total));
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
  // Where the experiments stand comes in after the page has loaded and pushes everything below it down. A tab
  // that has shown it before keeps its height free, so that Back and Reload come out where the reader was.
  const LATE = 'rush-overview-late', late = ['introStanding', 'introExperiments'].map((id) => document.getElementById(id));
  const width = () => document.documentElement.clientWidth;
  let returning = false;
  try {
    const known = JSON.parse(window.sessionStorage.getItem(LATE));
    if (known?.width === width()) {
      late.forEach((part, i) => { part.hidden = false; part.style.setProperty('--late', `${known.heights[i]}px`); });
      returning = ['back_forward', 'reload'].includes(performance.getEntriesByType('navigation')[0]?.type);
    }
  } catch { /* Without storage it comes in as on a first visit. */ }
  function noteHeights() {
    if (!host.offsetHeight || !late.at(-1).childElementCount) return; // Another view is open, or it is not in yet.
    const heights = late.map((part) => part.getBoundingClientRect().height);
    try { window.sessionStorage.setItem(LATE, JSON.stringify({ width: width(), heights })); } catch { /* see above */ }
  }
  // The part that the address names keeps its place until the reader moves the page. The page also moves by
  // itself while its fonts and that list come in, so only the reader's hand counts.
  let kept = null;
  function showSection() {
    const there = returning, section = location.hash.startsWith('#about-') && document.getElementById(location.hash.slice(1));
    returning = false;
    kept = null;
    if (!section || !host.contains(section)) return;
    const details = section.closest('details');
    if (details) details.open = true;
    if (there) return; // The browser itself goes back to the reader's place.
    section.scrollIntoView({block:'start'});
    kept = {section, top:section.getBoundingClientRect().top};
  }
  function keepPlace() {
    if (kept && Math.abs(kept.section.getBoundingClientRect().top - kept.top) > 1) kept.section.scrollIntoView({block:'start'});
  }
  for (const sign of ['wheel', 'touchstart', 'pointerdown', 'keydown']) window.addEventListener(sign, () => { kept = null; }, {capture:true, passive:true});
  window.addEventListener('hashchange',showSection);
  showSection();
  new ResizeObserver(() => { keepPlace(); noteHeights(); }).observe(host);
})();
