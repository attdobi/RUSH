// A digit graph that learned from labeled digits, with every one of them as a node of its own. In the
// middle is the question, around it the changes that the run kept, then the ten answers, and outside each
// answer the digits that show it. A dashed link leads from a digit to the answer the judge had given
// instead. Everything here is on record: the rules name their pictures, and the run that added them
// noted what the judge had read (GET /api/policy/graph). policy-graph.js draws it like any other graph.
(() => {
  'use strict';
  const { esc, count, plural } = window.rushStudyFormat;
  const ANSWERS = [...'0123456789'], LEAST = 12;
  // Each step has a colour, on its badge and around its digits.
  const SHOWN = ['shown-1', 'shown-2', 'shown-3', 'shown-4'];
  // How links lie over one another, the lowest first.
  const LINKS = ['shows', 'offers', 'misread', 'teaches'];
  const known = new Map();
  const imageOf = (src) => src.split('/').pop().replace(/\.\w+$/, '');
  const digitId = (src) => `digit:${imageOf(src)}`, answerId = (label) => `answer:${label}`;
  const an = (label) => (label === '8' ? 'an' : 'a');

  // The labeled digits of one version, each once, with all the rules that show it.
  function digitsOf(nodes) {
    const found = new Map();
    for (const node of nodes) for (const one of node.examples || []) {
      if (!one.src) continue;
      const id = digitId(one.src);
      if (!found.has(id)) found.set(id, { id, src: one.src, label: String(one.label), read: one.read, sure: one.sure, rules: [] });
      found.get(id).rules.push(node.id);
    }
    return [...found.values()];
  }

  // `versions` are the steps of the run. A digit keeps its place from the step that adds it to the last,
  // so the drawing is laid out for all digits of the steps that this page has read.
  function weave(payload, versions) {
    const at = (version) => `${payload.area}/${version}`;
    known.set(at(payload.version), digitsOf(payload.nodes));
    const all = new Map(versions.flatMap((version) => known.get(at(version)) || []).map((one) => [one.id, one]));
    const plan = [...all.values()];
    if (payload.area !== 'MNIST_Digits' || plan.length < LEAST || !plan.every(({ label }) => ANSWERS.includes(label))) return null;
    return { digits: known.get(at(payload.version)), plan };
  }

  const saidOf = ({ label, read }) => (!read ? 'labeled digit' : read === label ? 'read right' : `read as ${read}`);

  // Turns the rules of a graph into its steps, and adds the digits and the ten answers. `join` adds a link.
  function extend(model, web, rootId, join) {
    const rules = model.nodes.filter((node) => node.id !== rootId);
    rules.forEach((node, index) => {
      const digits = web.digits.filter((one) => one.rules.includes(node.id));
      Object.assign(node, { kind: 'change', order: index + 1, tone: SHOWN[index % SHOWN.length], digits, inWords: !/^Misread: |by example$/.test(node.title), pictures: [] });
      join(rootId, node.id, 'root-link');
    });
    const tone = new Map(rules.map((node) => [node.id, node.tone]));
    for (const label of ANSWERS) {
      model.nodes.push({ id: answerId(label), extra: true, kind: 'answer', label, title: `The answer ${label}`, key: label, parent: rootId, pictures: [], learned: '', grown: '' });
      join(rootId, answerId(label), 'offers');
    }
    for (const one of web.digits) {
      model.nodes.push({ ...one, extra: true, kind: 'labeled', title: `${one.label}, ${saidOf(one)}`, key: one.label, parent: one.rules[0], tone: tone.get(one.rules[0]), pictures: [], learned: '', grown: '' });
      one.rules.forEach((rule) => join(rule, one.id, 'shows', tone.get(rule)));
      join(one.id, answerId(one.label), 'teaches');
      if (one.read && one.read !== one.label) join(one.id, answerId(one.read), 'misread');
    }
  }

  // ---- places -------------------------------------------------------------------

  // Places along an ellipse, clockwise from the top. Pictures are upright squares, so a step counts by its
  // longer side: on a slant they need more way to keep their corners apart.
  function around(a, b, steps = 720) {
    const points = [[0, -b, 0]];
    let length = 0;
    for (let i = 1; i <= steps; i += 1) {
      const t = 2 * Math.PI * i / steps - Math.PI / 2, p = [Math.cos(t) * a, Math.sin(t) * b], last = points[i - 1];
      length += Math.max(Math.abs(p[0] - last[0]), Math.abs(p[1] - last[1]));
      points.push([...p, length]);
    }
    return { length, at(share) {
      const want = (((share % 1) + 1) % 1) * length, i = Math.max(1, points.findIndex((p) => p[2] >= want));
      const [p, q] = [points[i - 1], points[i]], f = (want - p[2]) / (q[2] - p[2] || 1);
      return { x: p[0] + (q[0] - p[0]) * f, y: p[1] + (q[1] - p[1]) * f };
    } };
  }

  function layout(model, width, height, rootId) {
    const small = width < 560, margin = small ? 9 : 14, cx = width / 2, cy = height / 2, clamp = (low, x, high) => Math.max(low, Math.min(high, x));
    // The digits stand by their right answers. An answer without a digit still has its place.
    const groups = ANSWERS.map((label) => ({ label, digits: model.web.plan.filter((one) => one.label === label) }));
    const GAP = 0.55, slots = groups.reduce((sum, { digits }) => sum + Math.max(1, digits.length) + GAP, 0);
    let size = 30;
    for (let i = 0; i < 4; i += 1) {
      const a = cx - margin - size / 2, b = cy - margin - size / 2;
      size = clamp(22, around(a, b).length / slots * 0.89, 62);
    }
    const a = cx - margin - size / 2, b = cy - margin - size / 2, outer = around(a, b);
    const r = clamp(12, size * 0.44, 20), reach = size / 2 + r + clamp(9, size * 0.42, 24);
    const rules = model.nodes.filter((node) => node.kind === 'change');
    rules.forEach((node) => Object.assign(node, badge(node, small)));
    // The badges of the steps stand around the question and clear of each other.
    const inner = [a - reach, b - reach], wide = Math.max(0, ...rules.map((node) => node.badge.w)), core = [Math.max(inner[0] * 0.5, (wide + 14) / Math.sqrt(3)), inner[1] * 0.52];
    const pos = new Map(), put = (id, x, y, radius) => pos.set(id, { x: cx + x, y: cy + y, angle: Math.atan2(y, x), r: radius });
    let slot = -(Math.max(1, groups[0].digits.length) + GAP) / 2;
    for (const { label, digits } of groups) {
      const share = Math.max(1, digits.length) + GAP;
      digits.forEach((one, index) => { const p = outer.at((slot + GAP / 2 + index + 0.5) / slots); put(one.id, p.x, p.y, size / 2); });
      const mid = outer.at((slot + share / 2) / slots), turn = Math.atan2(mid.y / b, mid.x / a);
      put(answerId(label), Math.cos(turn) * inner[0], Math.sin(turn) * inner[1], r);
      slot += share;
    }
    const parentOf = new Map();
    put(rootId, 0, 0, small ? 15 : 18);
    rules.forEach((node, index) => {
      const turn = -Math.PI / 2 + 2 * Math.PI * index / Math.max(3, rules.length);
      put(node.id, Math.cos(turn) * core[0], Math.sin(turn) * core[1], small ? 13 : 15);
    });
    for (const node of model.nodes) {
      const at = pos.get(node.id);
      Object.assign(node, { r: at?.r || 0, halo: node.badge ? node.badge.w / 2 : at?.r || 0, lines: [], plate: false, pictureSize: 0, labelWidth: 0, labelHeight: 0, size });
      if (node.kind !== 'change') node.inside = node.id === rootId ? '?' : node.kind === 'answer' ? node.label : '';
      if (node.id === rootId) continue;
      parentOf.set(node.id, node.parent || rootId);
    }
    return { rootId, parentOf, cx, cy, clearance: 0, pos, home: { k: 1, x: 0, y: 0 }, far: Math.max(a, b), web: true,
      rings: [{ rx: a, ry: b }, { rx: inner[0], ry: inner[1] }], path };
  }

  // A change is a badge that says what it is: a rule in words, or how many labeled digits.
  function badge(node, small) {
    const text = node.inWords ? 'Rule' : `+${node.digits.length} digits`, h = small ? 25 : 28;
    return { inside: text, badge: { w: Math.round(text.length * (small ? 7.1 : 7.8) + 20), h } };
  }

  // A misread digit's link swings through the middle, the more the farther the wrong answer is.
  function path(link, a, b, { cx, cy }) {
    const f = (value) => Math.round(value * 10) / 10;
    if (link.kind !== 'misread') return `M${f(a.x)},${f(a.y)}L${f(b.x)},${f(b.y)}`;
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2, far = Math.hypot(a.x - b.x, a.y - b.y) / Math.hypot(cx, cy), pull = Math.min(0.62, 0.22 + 0.4 * far);
    return `M${f(a.x)},${f(a.y)}Q${f(mx + (cx - mx) * pull)},${f(my + (cy - my) * pull)} ${f(b.x)},${f(b.y)}`;
  }

  // ---- drawing --------------------------------------------------------------------

  // Its picture, and for a change its badge in place of a ball.
  function paint(group, node) {
    if (node.kind === 'change') {
      const { w, h } = node.badge;
      group.select('.policy-node-shape').attr('d', `M${h / 2 - w / 2},${-h / 2}H${w / 2 - h / 2}A${h / 2},${h / 2} 0 0,1 ${w / 2 - h / 2},${h / 2}H${h / 2 - w / 2}A${h / 2},${h / 2} 0 0,1 ${h / 2 - w / 2},${-h / 2}Z`);
      group.select('.policy-node-hit').attr('r', w / 2);
      group.selectAll('.policy-node-halo,.policy-node-focus').attr('r', w / 2 + 5);
      return;
    }
    if (node.kind !== 'labeled') return;
    const body = group.select('.policy-node-body'), { size } = node, s = Math.round(size * 10) / 10;
    group.select('.policy-node-shape').attr('d', `M${-s / 2},${-s / 2}H${s / 2}V${s / 2}H${-s / 2}Z`);
    if (body.select('image').empty()) body.insert('image', '.policy-node-shape').attr('href', `/api/thumbnail?path=${encodeURIComponent(node.src)}`);
    body.select('image').attr('x', -s / 2).attr('y', -s / 2).attr('width', s).attr('height', s);
    group.select('.policy-node-hit').attr('r', Math.max(15, s / 2 + 2));
  }

  // ---- words ----------------------------------------------------------------------

  const picture = ({ src }, alt = '') => `<img src="/api/thumbnail?path=${encodeURIComponent(src)}" alt="${esc(alt)}" decoding="async">`;
  const tiles = (digits, under) => `<ul class="web-tiles">${digits.map((one) => `<li><button type="button" data-node-id="${esc(one.id)}">${picture(one)}<span>${under(one)}</span></button></li>`).join('')}</ul>`;

  // The side panel for a step, a digit or an answer. The words of a rule come from its file.
  function card(model, id) {
    const node = model?.web && model.nodes.find((one) => one.id === id);
    if (node?.kind === 'change') return { name: `Step ${node.order}`, tone: node.tone, html: `<div class="web-card">${node.inWords
      ? `<h3>A rule in words</h3><p data-rule-words="${esc(id)}"></p><p>Its ${plural(node.digits.length, 'labeled digit')}:</p>`
      : `<h3>${plural(node.digits.length, 'labeled digit')}</h3><p>Digits the model had misread. Now it sees them with their right answers whenever it reads a digit. This step has no words.</p>`}
      ${tiles(node.digits, (one) => `<b class="web-is">${esc(one.label)}</b>${esc(saidOf(one))}`)}
      <p><button type="button" class="web-more" data-whole-record="${esc(id)}">Its file, iteration and links <span aria-hidden="true">→</span></button></p></div>` };
    if (node?.kind === 'labeled') {
      const wrong = node.read && node.read !== node.label, sure = node.sure == null ? '' : `, ${Math.round(100 * node.sure)}% sure`;
      return { name: 'Labeled digit', tone: node.tone, html: `<div class="web-card web-digit">${picture(node, `A handwritten ${node.label}`)}<div><h3>This is ${an(node.label)} ${esc(node.label)}</h3>
        <p>${wrong ? `The dashed line leads to the model's earlier guess, <b class="web-wrong">${esc(node.read)}</b>${sure}.` : node.read ? `The model had read it right${sure}.` : ''} The green line leads to its right answer, ${esc(node.label)}.</p>
        <p>The prompt for every new digit holds this picture with its label. The lines are for people. The model never sees them.</p>
        <p class="web-chips">${node.rules.map((rule) => model.nodes.find((one) => one.id === rule)).filter(Boolean).map((rule) => `<button type="button" class="web-chip ${rule.tone}" data-node-id="${esc(rule.id)}"><i aria-hidden="true"></i>Step ${rule.order}: ${wordsOf(rule)}</button>`).join('')}</p></div></div>` };
    }
    if (node?.kind !== 'answer') return null;
    const { label } = node, digits = model.nodes.filter((one) => one.kind === 'labeled'), shows = digits.filter((one) => one.label === label), taken = digits.filter((one) => one.read === label && one.label !== label);
    return { name: 'Answer', tone: 'shown-answer', html: `<div class="web-card"><h3>The answer ${esc(label)}</h3>
      ${shows.length ? `<p>${plural(shows.length, 'labeled digit')} ${shows.length === 1 ? 'shows' : 'show'} the model what ${an(label)} ${esc(label)} can look like.</p>${tiles(shows, (one) => esc(saidOf(one)))}` : `<p>No labeled digit shows ${an(label)} ${esc(label)}.</p>`}
      ${taken.length ? `<p>${taken.length === 1 ? 'One other was' : `${count(taken.length)} others were`} read as ${esc(label)}:</p>${tiles(taken, (one) => `is ${an(one.label)} <b>${esc(one.label)}</b>`)}` : ''}</div>` };
  }

  // The small card beside the pointer.
  const wordsOf = (node) => (node.inWords ? 'a rule in words' : plural(node.digits.length, 'labeled digit'));
  const tip = (node) => `<p class="pgx-card-title">${node.kind === 'change' ? `Step ${node.order}: ${wordsOf(node)}`
    : node.kind === 'labeled' ? `${node.label === '8' ? 'An' : 'A'} ${esc(node.label)}${node.read ? `, ${esc(saidOf(node))}` : ''}` : esc(node.title)}</p>`;

  // What stands under the drawing: the step, and what the links mean.
  function note(model, list, at) {
    const steps = model.nodes.filter((node) => node.kind === 'change'), added = steps.find((node) => node.order === at), all = model.nodes.filter((node) => node.kind === 'labeled').length;
    if (!added) return '<b>The simple question.</b> Ten answers are possible, and nothing is learned yet.';
    const shown = added.digits.length, again = added.digits.filter((one) => steps.some((node) => node.order < at && node.digits.includes(one))).length;
    const what = `${added.inWords ? 'a rule in words, with ' : ''}${plural(shown, 'labeled digit')}`;
    return `<b>Step ${at} of ${list.length - 1}.</b> The run added ${what}${again ? `, ${again} of them already there` : ''}.${at > 1 ? ` Now ${count(all)} in all.` : ''}`;
  }
  // One digit of this step that the model had misread, picked out with its card. The Overview reads an 8
  // that was taken for a 2 (graph-or-tree.js), so the same mix-up comes first.
  function exampleLink(model) {
    const mistakes = model.web.digits.filter((one) => one.read && one.read !== one.label);
    const digit = mistakes.find((one) => one.label === '8' && one.read === '2') || mistakes[0];
    return digit ? ` <button type="button" class="grow-example" data-example-digit="${esc(digit.id)}">See ${an(digit.label)} ${esc(digit.label)} once read as ${esc(digit.read)} <span aria-hidden="true">→</span></button>` : '';
  }
  const KEYS = `<span><i class="is-teaches"></i>its right answer</span><span><i class="is-misread"></i>an earlier wrong guess</span><span><i class="is-shows"></i>the step that added it</span>`;

  // With a step, its digits' links to the answers are lit too: their keys, and the answers.
  function reach(model, id) {
    const node = model.nodes.find((one) => one.id === id);
    const own = new Set(node?.kind === 'change' ? node.digits.map((one) => one.id) : []), links = model.links.filter((link) => own.has(link.sourceId));
    return [new Set(links.map((link) => link.key)), [...own, ...links.map((link) => link.targetId)]];
  }

  // The side panel while nothing is chosen: the question and the steps, each a button.
  function panel(model, question) {
    const steps = model.nodes.filter((node) => node.kind === 'change');
    return `<div class="policy-rules web-card web-steps"><h3>What the model learned</h3>
      <p class="policy-rules-question">${esc(question || '')}</p>
      ${steps.length ? `<ol>${steps.map((node, index) => `<li class="${node.tone}"><button type="button" data-node-id="${esc(node.id)}">${node.inWords ? 'A rule in words' : `${index ? count(node.digits.length) : plural(node.digits.length, 'labeled digit')}${index ? ' labeled digits' : ''}`}</button>
        ${node.inWords ? `<p data-rule-words="${esc(node.id)}"></p>` : `<p>${steps.slice(0, index).some((one) => !one.inWords) ? 'More, from what it still misread.' : 'Digits it had misread, each with its right answer.'}</p>`}</li>`).join('')}</ol>
      <p class="muted">Choose a digit or an answer to see what it is about.</p>` : '<p class="muted">Nothing yet. The model gets only this question.</p>'}</div>`;
  }

  window.rushDigitWeb = { LINKS, KEYS, weave, extend, layout, paint, card, tip, note, panel, reach, exampleLink };
})();
