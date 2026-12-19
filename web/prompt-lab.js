// A local teaching example. The graph supplies related reading only. Neither
// its edges nor run, review or evaluation data are inputs to the learner.
(() => {
  const $ = selector => document.querySelector(selector);
  const host = $('#labTree');
  if (!host) return;

  const digits = window.rushActiveDemo()?.id === 'mnist';
  const example = digits ? {
    title: 'Handwritten 4 or 9',
    labels: ['Digit 9', 'Digit 4'],
    questions: ['Rounded top loop?', 'Straight crossbar?'],
    hints: ['Look for a closed, rounded upper loop.', 'Check for a bar crossing a straight right stroke.'],
    sources: [['MD.digit.9', 'Digit 9'], ['MD.digit.4', 'Digit 4']],
    counts: [[2, 1], [4, 4], [4, 0], [2, 1]]
  } : {
    title: 'Retouched portraits',
    labels: ['AI-generated', 'Camera photo'],
    questions: ['Verified AI disclosure?', 'Retouching documented?'],
    hints: ['The disclosure must refer to this exact image.', 'Check for a record of conventional skin retouching.'],
    sources: [['GA.provenance.synthetic_disclosure', 'AI disclosure'], ['GA.boundary.photo_editing', 'Photo editing']],
    counts: [[3, 3], [3, 3], [4, 0], [2, 1]]
  };

  const { labels, questions } = example;
  const combinations = [[true, true], [true, false], [false, true], [false, false]];
  const rows = example.counts.map(([count, positive], i) => ({ count, positive, answers: combinations[i] }));
  const defaults = [false, true];
  let answers = [...defaults];
  let tree = RushDecisionTree.fit(rows);
  const baseline = tree;
  const options = [true, false, null];
  const answerText = value => value === true ? 'Yes' : value === false ? 'No' : 'Unknown';
  const outcome = value => value === null ? 'Review' : labels[value ? 0 : 1];
  const icon = path => `<svg viewBox="0 0 24 24" class="glyph" aria-hidden="true"><path d="${path}"/></svg>`;
  const fork = icon('m12 3 8 8-8 8-8-8zM12 3v-2m0 18v4');
  const review = icon('M15 15l6 6M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Z');
  const inspect = icon('M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5M8 12h8m-4-4v8');
  const labelIcons = [
    icon('M14 3c0 6-3 9-9 9 6 0 9 3 9 9 0-6 3-9 8-9-5 0-8-3-8-9ZM5 2v5M2.5 4.5h5'),
    icon('M3 7h4l2-3h6l2 3h4a1 1 0 0 1 1 1v11H2V8a1 1 0 0 1 1-1ZM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0')
  ];
  const decisionIcon = value => value === null ? review : digits
    ? icon('M3 6V3h4m10 0h4v4m0 10v4h-4M7 21H3v-4m4-5 3 3 7-7')
    : labelIcons[value ? 0 : 1];

  function controls(feature) {
    return `<fieldset class="lab-question">
      <legend>${questions[feature]}</legend>
      <div>${options.map((value, i) => `<label>
        <input type="radio" name="lab-${feature}" data-lab-feature="${feature}" value="${i}">
        <span>${answerText(value)}</span>
      </label>`).join('')}</div>
      <p>${example.hints[feature]}</p>
    </fieldset>`;
  }

  function trainingRow(row, i) {
    const description = row.answers.map((a, j) => questions[j] + ' ' + answerText(a)).join(' · ');
    return `<tr>${row.answers.map(answer => `<td>${answerText(answer)}</td>`).join('')}
      <td><select data-lab-count="${i}" aria-label="${labels[0]} count for ${description}">
        ${Array.from({ length: row.count + 1 }, (_, n) =>
          `<option value="${n}" ${n === row.positive ? 'selected' : ''}>${n}</option>`).join('')}
      </select></td><td id="labOther${i}"></td></tr>`;
  }

  host.innerHTML = `
    <div class="lab-workspace">
      <div class="lab-map">
        <div class="lab-bar">
          <div><h2>${example.title}</h2><p>${tree.count} synthetic examples<span class="lab-map-hint"> · Select a node to inspect</span></p></div>
          <label>Max depth <select id="labDepth">
            <option value="1">1</option><option value="2" selected>2</option>
          </select></label>
        </div>
        <div class="lab-canvas" role="group" aria-label="Learned decision tree">
          <div id="labDiagram"></div>
        </div>
        <div class="lab-key">
          <span class="lab-class-a">${labels[0]}</span><span class="lab-class-b">${labels[1]}</span>
          <span class="lab-route">Active path</span><span class="lab-review">Review</span>
        </div>
      </div>
      <aside id="labCase" class="lab-case" aria-label="Test a case">
        <div class="lab-bar">
          <h2>Test a case</h2>
          <button type="button" id="labReset">${icon('M3 4v6h6M3 10a9 9 0 1 1 2 8')}Reset case</button>
        </div>
        <div class="lab-inputs">${questions.map((_, i) => controls(i)).join('')}</div>
        <div id="labResult" tabindex="-1" role="status" aria-live="polite" aria-atomic="true"></div>
      </aside>
      <aside id="labInspect" class="lab-case" aria-labelledby="labNodeTitle" hidden></aside>
    </div>
    <div class="lab-guides" id="labGuides"></div>
    <details class="lab-training">
      <summary>${icon('M3 5h18v14H3zm0 5h18m-18 4h18M9 5v14')}Training examples <span id="labTrainingState"></span></summary>
      <div class="lab-editor">
        <div>
          <h3>Change a label</h3>
          <p>Each row groups cases with the same answers. Change the number labeled “${labels[0]}” to refit the tree. The rest take the other label.</p>
          <p>Edits stay in this tab until you reload or restore the examples. No policy or run is updated.</p>
          <button type="button" id="labRestore">Restore training examples</button>
        </div>
        <table aria-label="Synthetic training label counts">
          <thead><tr>${[...questions, ...labels].map(text => `<th scope="col">${text}</th>`).join('')}</tr></thead>
          <tbody>${rows.map(trainingRow).join('')}</tbody>
        </table>
        <div id="labComparison" role="status" aria-live="polite"></div>
      </div>
      <div class="lab-method">
        <h3>How the tree learns</h3>
        <p>The questions are written by hand. At each split the tree picks the question that reduces label mixing the most, measured by weighted Gini impurity. Each branch needs at least ${RushDecisionTree.minimum} examples. Ties follow the question order above.</p>
        <p id="labGain"></p>
        <p>A leaf needs unanimous labels to make a call. Mixed labels or an unknown answer on the path send the case to review. Counts describe these examples only. The tree has had no independent evaluation.</p>
      </div>
    </details>`;

  // Each segment stands for one training example, in legend order.
  function composition(node) {
    const counts = [node.positive, node.count - node.positive];
    return `<span class="lab-stripe" aria-hidden="true">${counts.map((n, i) =>
      `<i class="lab-class-${i ? 'b' : 'a'}"></i>`.repeat(n)).join('')}</span>`;
  }

  const titleFor = node => node.feature === undefined ? outcome(node.decision) : questions[node.feature];
  const pathText = path => [...path].map(letter => answerText(letter === 'Y')).join(' then ');

  // Node selection only inspects. Branch buttons replay the full path to
  // that branch, including an inactive parent.
  function diagram(node, active = true, path = '') {
    const chosen = active ? ' is-on' : '';
    const split = node.feature !== undefined;
    const title = titleFor(node);
    const card = `<button type="button" data-lab-inspect="${path || 'root'}" aria-controls="labInspect"
      aria-pressed="false" class="lab-node ${split ? 'lab-split' : 'lab-leaf'}${chosen}${node.decision === null ? ' is-review' : ''}"
      aria-label="Inspect ${pathText(path) || 'root'} · ${title} · ${node.count} examples · ${labels[0]} ${node.positive}, ${labels[1]} ${node.count - node.positive}${active ? ' · active path' : ''}">
      <small>${split ? fork : decisionIcon(node.decision)} ${node.count} examples</small>
      <strong>${title}</strong>
      ${composition(node)}
      <span class="lab-magnify">${inspect}</span>
    </button>`;
    if (!split) return card;
    const branches = [true, false].map(yes => {
      const key = path + (yes ? 'Y' : 'N');
      const taken = active && answers[node.feature] === yes;
      return `<div class="lab-branch${taken ? ' is-on' : ''}">
        <button type="button" data-lab-path="${key}" aria-pressed="${taken}"
          aria-label="Follow branch ${pathText(key)}">${answerText(yes)}</button>
        ${diagram(yes ? node.yes : node.no, taken, key)}
      </div>`;
    }).join('');
    return `${card}<div class="lab-fork">${branches}</div>`;
  }

  // Tree depth can change, and the second question may be chosen first.
  function branch(path) {
    let node = tree;
    const steps = [];
    for (const letter of path) {
      const answer = letter === 'Y';
      steps.push({ feature: node.feature, answer });
      node = answer ? node.yes : node.no;
    }
    return { node, steps };
  }

  function inspectNode(button) {
    const path = button.dataset.labInspect === 'root' ? '' : button.dataset.labInspect;
    const { node, steps } = branch(path);
    const split = node.feature !== undefined;
    const panel = $('#labInspect');
    const selected = $('#labDiagram [data-lab-inspect][aria-pressed="true"]');
    selected?.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-pressed', 'true');
    const rule = steps.map(({ feature, answer }) =>
      `<li>${questions[feature]} <b>${answerText(answer)}</b></li>`).join('');
    const stop = node.decision !== null ? 'All labels agree, so the tree assigns that label.'
      : steps.length === Number($('#labDepth').value) ? 'The depth limit stops the split. Mixed labels require review.'
      : 'No further split reduces label mixing. Mixed labels require review.';
    const reason = split
      ? `This question reduces Gini impurity from ${node.impurity.toFixed(3)} to ${(node.impurity - node.gain).toFixed(3)} across both branches.`
      : stop;
    panel.innerHTML = `
      <div class="lab-bar">
        <h2>Node details</h2>
        <button type="button" id="labClose">Back to case ${icon('m6 6 12 12M6 18 18 6')}</button>
      </div>
      <div class="lab-evidence">
        <div>
          <small>${split ? 'Split' : 'Leaf'} · Depth ${steps.length}</small>
          <h3 id="labNodeTitle" tabindex="-1">${titleFor(node)}</h3>
          ${rule ? `<ol class="lab-rule" aria-label="Conditions to reach this node">${rule}</ol>` : '<p>All examples start here.</p>'}
        </div>
        <div class="lab-distribution">
          <div><span class="lab-class-a">${labels[0]} · ${node.positive}</span>
            <span class="lab-class-b">${labels[1]} · ${node.count - node.positive}</span></div>
          ${composition(node)}
        </div>
        <div>
          <dl class="lab-stats">
            <div><dt>Support</dt><dd>${node.count} of ${tree.count}</dd></div>
            <div><dt>Gini</dt><dd>${node.impurity.toFixed(3)}</dd></div>
            <div><dt>Split gain</dt><dd>${split ? node.gain.toFixed(3) : '—'}</dd></div>
          </dl>
          <p>${reason}</p>
        </div>
        <button id="labFollow" type="button" data-route="${path}">
          ${split ? 'Test from this question' : 'Replay this path'} ${icon('M4 12h16m-6-6 6 6-6 6')}
        </button>
      </div>`;
    $('#labCase').hidden = true;
    panel.hidden = false;
    $('#labNodeTitle').focus({ preventScroll: true });
    panel.scrollIntoView({ block: 'nearest' });
  }

  function closeInspector(restoreFocus = false) {
    if ($('#labInspect').hidden) return;
    const selected = $('#labDiagram [data-lab-inspect][aria-pressed="true"]');
    selected?.setAttribute('aria-pressed', 'false');
    $('#labInspect').hidden = true;
    $('#labCase').hidden = false;
    if (restoreFocus) selected?.focus();
  }

  function showCase() {
    closeInspector();
    const result = RushDecisionTree.trace(tree, answers);
    const original = RushDecisionTree.trace(baseline, answers);
    const { steps, decision, leaf } = result;
    const last = steps.at(-1);
    const explanation = !leaf ? `“${questions[last.feature]}” is unknown. Check the evidence before deciding.`
      : decision === null ? `The labels disagree. ${leaf.positive} of ${leaf.count} examples here are labeled “${labels[0]}”.`
      : `All ${leaf.count} examples on this path share this label.`;
    const path = steps.map(step => answerText(step.answer)).join(' → ') || 'No split';
    $('#labResult').classList.toggle('is-review', decision === null);
    $('#labResult').innerHTML = `<div><small>Outcome</small><span>${path}</span></div>
      <strong>${decisionIcon(decision)}${outcome(decision)}</strong>
      <p>${explanation}</p>
      ${original.decision !== decision ? `<p>Original tree · ${outcome(original.decision)}</p>` : ''}`;
    host.querySelectorAll('.lab-question').forEach((el, i) => {
      el.disabled = !steps.some(step => step.feature === i);
      el.querySelector('p').textContent = el.disabled ? 'Skipped on this path.' : example.hints[i];
      el.querySelectorAll('input')[options.indexOf(answers[i])].checked = true;
    });
    const focusedPath = document.activeElement?.dataset.labPath;
    $('#labDiagram').innerHTML = diagram(tree);
    if (focusedPath) host.querySelector(`[data-lab-path="${focusedPath}"]`)?.focus({ preventScroll: true });
  }

  function compareDecisions() {
    const changes = [];
    combinations.forEach((pair, i) => {
      const before = RushDecisionTree.trace(baseline, pair).decision;
      const after = RushDecisionTree.trace(tree, pair).decision;
      if (before !== after) changes.push(`<button type="button" data-lab-replay="${i}">
        ${pair.map(answerText).join(' / ')} · ${outcome(before)} → ${outcome(after)}
      </button>`);
    });
    const comparison = $('#labComparison');
    comparison.innerHTML = `<h3>${changes.length} of 4 answer pairs changed</h3>
      <p>Compared with the original depth 2 tree, using the question order in the table.${changes.length ? ' Select a change to replay it.' : ''}</p>
      ${changes.join('')}`;
  }

  function refit() {
    tree = RushDecisionTree.fit(rows, Number($('#labDepth').value));
    const changed = rows.some((row, i) => row.positive !== example.counts[i][1]);
    $('#labRestore').disabled = !changed;
    compareDecisions();
    $('#labTrainingState').textContent = changed ? 'Edited locally' : 'View and edit';
    rows.forEach((row, i) => { $('#labOther' + i).textContent = row.count - row.positive; });
    $('#labGain').textContent = tree.gain
      ? `The first question is “${questions[tree.feature]}” with a Gini decrease of ${tree.gain.toFixed(3)}.`
      : 'Neither question reduces label mixing. The tree stops at the root.';
    showCase();
  }

  host.addEventListener('change', event => {
    const { labFeature, labCount } = event.target.dataset;
    if (labFeature !== undefined) {
      answers[labFeature] = options[Number(event.target.value)];
      showCase();
    } else if (labCount !== undefined || event.target.id === 'labDepth') {
      if (labCount !== undefined) rows[labCount].positive = Number(event.target.value);
      refit();
    }
  });

  host.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !$('#labInspect').hidden) closeInspector(true);
  });

  host.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const { labPath, labSource, labReplay, labInspect } = button.dataset;
    if (labInspect !== undefined) {
      if (button.getAttribute('aria-pressed') === 'true') closeInspector(true);
      else inspectNode(button);
    } else if (button.id === 'labClose') {
      closeInspector(true);
    } else if (button.id === 'labFollow') {
      const { steps, node } = branch(button.dataset.route);
      answers = questions.map(() => null);
      for (const { feature, answer } of steps) answers[feature] = answer;
      showCase();
      const next = node.feature === undefined ? $('#labResult') : $(`[name="lab-${node.feature}"]:checked`);
      next.focus({ preventScroll: true });
      $('#labCase').scrollIntoView({ block: 'nearest' });
    } else if (labPath) {
      for (const { feature, answer } of branch(labPath).steps) answers[feature] = answer;
      showCase();
    } else if (labReplay !== undefined) {
      answers = [...combinations[labReplay]];
      showCase();
      $('#labResult').focus({ preventScroll: true });
      $('#labResult').scrollIntoView({ block: 'end' });
    } else if (labSource) {
      window.rushOpenPolicyNode(labSource);
    } else if (button.id === 'labReset') {
      answers = [...defaults];
      showCase();
    } else if (button.id === 'labRestore') {
      rows.forEach((row, i) => {
        row.positive = example.counts[i][1];
        host.querySelector(`[data-lab-count="${i}"]`).value = row.positive;
      });
      refit();
    }
  });

  function showSources() {
    const graph = window.rushPolicyGraphInfo?.();
    const cycleVersion = $('#experimentKgCycles').dataset.version;
    const mismatch = graph && cycleVersion && graph.version !== cycleVersion;
    $('#labViewing').hidden = !mismatch;
    $('#labViewing').textContent = mismatch
      ? `Browsing ${graph.version}. The selected cycle used ${cycleVersion}. Select a cycle to return to its policy.` : '';
    const sources = example.sources.filter(([id]) => graph?.ids.includes(id));
    const guides = $('#labGuides');
    guides.innerHTML = sources.length ? `<span></span>${sources.map(([id, title]) =>
      `<button type="button" data-lab-source="${id}">${title} ↗</button>`).join('')}` : '';
    if (sources.length) guides.firstChild.textContent = `Related guidelines · ${graph.version}`;
  }

  function showView() {
    if (!document.body.classList.contains('view-prompt-lab')) return;
    const graph = location.hash === '#policyEvolution';
    host.hidden = graph;
    $('#policyEvolution').hidden = !graph;
    $('#labIntro').textContent = graph ? 'Explore versioned guidelines and compare changes across run cycles.'
      : 'Test a rule learned from synthetic examples. The experiment policy stays unchanged.';
    document.querySelectorAll('.lab-head a').forEach(link => {
      if (link.hash === location.hash) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });
  }

  window.addEventListener('rush-view-changed', showView);
  window.addEventListener('rush-policy-graph-changed', showSources);
  refit();
  showSources();
  showView();
})();
