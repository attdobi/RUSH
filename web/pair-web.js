// A digit graph that grew on a second look (pipeline/experiment/pair_growth.py). The model is asked again
// about a digit that it is in doubt about, always between two answers. So the ten digits stand in a ring, and
// between two of them lies what is on record for this pair: each dot is a labeled digit from training that was
// in this doubt, on the side of its right answer, and each small page is a line in words. The lines go along when
// the model is asked again. The dots do not: it then sees the labeled digits that look most like the new one,
// picked from all of them. The graph's own files name pairs, digits and lines. policy-graph.js draws them with the
// same parts as the web of digits (digit-web.js).
(() => {
  'use strict';
  const { esc, count, plural, pictureUrl } = window.rushStudyFormat;
  const DIGITS = [...'0123456789'], FIRST = 12, LISTED = 8;
  const ROOT = /\.root$/, DIGIT = /^MD\.digit\.(\d)$/, PAIR = /^MD\.boundary\.(\d)_vs_(\d)$/, LINE = /^(MD\.boundary\.\d_vs_\d)\.line_(\d+)$/;
  // How far out a pair stands, by how many places its two digits are apart on the ring.
  const FAR = [0, 0.86, 0.72, 0.57, 0.41, 0.24];
  const LINKS = [], known = new Map();
  const an = (label) => (label === '8' ? 'an' : 'a');
  const listOf = (words) => (words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} and ${words.at(-1)}`);

  // The parts of one version, or nothing where the graph holds anything else.
  function partsOf(nodes) {
    const pairs = new Map(), lines = [], digits = [];
    for (const node of nodes) {
      if (PAIR.test(node.id)) pairs.set(node.id, { cases: (node.examples || []).filter((one) => one.src), lines: 0 });
      else if (LINE.test(node.id)) lines.push(LINE.exec(node.id)[1]);
      else if (DIGIT.test(node.id)) digits.push(node.id);
      else if (!ROOT.test(node.id)) return null;
    }
    if (digits.length !== DIGITS.length || !lines.every((id) => pairs.has(id))) return null;
    lines.forEach((id) => { pairs.get(id).lines += 1; });
    return { pairs, grown: [...pairs.values()].some((one) => one.cases.length) };
  }

  // `versions` are the steps of the run. A step before the first pair is drawn this way too, as soon as this
  // page has read a later one. Each pair gets the room that it needs in the step with the most hard cases.
  function weave(payload, versions) {
    if (payload.area !== 'MNIST_Digits') return null;
    const at = (version) => `${payload.area}/${version}`;
    known.set(at(payload.version), partsOf(payload.nodes));
    const steps = versions.map((version) => known.get(at(version))).filter(Boolean);
    if (!known.get(at(payload.version)) || !steps.some((step) => step.grown)) return null;
    const most = new Map();
    for (const { pairs } of steps) for (const [id, { cases }] of pairs) most.set(id, Math.max(most.get(id) || 0, cases.length));
    return { most };
  }

  // Names what each node is, and how each link of the files (`model.links`, by their keys) is drawn. A pair's
  // link to a digit is as wide as that digit has hard cases. The question's links to its ten answers and a
  // line's link to its pair stay out of the drawing (`is-bare`): the one goes without saying, and the page of
  // a line hangs at its pair.
  function extend(model, web, rootId) {
    const byId = new Map(model.nodes.map((node) => [node.id, node]));
    for (const node of model.nodes) {
      const [digit, pair, line] = [DIGIT, PAIR, LINE].map((form) => form.exec(node.id));
      if (digit) Object.assign(node, { kind: 'answer', label: digit[1], key: digit[1], pictures: [] });
      if (pair) Object.assign(node, { kind: 'pair', between: pair.slice(1), cases: node.pictures, words: [], key: `${pair[1]}/${pair[2]}`, pictures: [] });
      if (line) Object.assign(node, { kind: 'line', pair: byId.get(line[1]), number: Number(line[2]), key: `${line[2]}`, pictures: [] });
    }
    model.nodes.filter((node) => node.kind === 'line').sort((a, b) => a.number - b.number).forEach((node) => node.pair.words.push(node));
    // For someone who hears the page: what a node holds.
    model.nodes.forEach((node) => { if (node.kind === 'pair') node.spoken = `${node.title}: ${casesOf(node)}${linesOf(node)}`; if (node.kind === 'line') node.spoken = `Line ${node.number} in words for ${node.pair.title}`; });
    const order = ['answer', 'pair', 'line'], rank = (node) => order.indexOf(node.kind);
    model.nodes.sort((a, b) => rank(a) - rank(b));
    const sideOf = (pair, label) => pair.cases.filter((one) => String(one.label) === label).length;
    const top = Math.max(1, ...model.nodes.flatMap((node) => (node.kind === 'pair' ? node.between.map((label) => sideOf(node, label)) : [])));
    for (const link of model.links.values()) {
      const ends = [byId.get(link.sourceId), byId.get(link.targetId)], pair = ends.find((node) => node.kind === 'pair'), digit = ends.find((node) => node.kind === 'answer');
      const cases = pair && digit ? sideOf(pair, digit.label) : 0;
      link.tone = !pair || !digit ? 'is-bare' : `flow-${cases ? Math.max(1, Math.round(5 * Math.sqrt(cases / top))) : 0}`;
    }
  }

  // ---- places -------------------------------------------------------------------

  // Where a pair stands: on the middle of the shorter way between its two digits, in places of the ring from 0.
  // Two digits that face each other have two such middles. Every second of these pairs takes the other one.
  function middleOf([low, high]) {
    const [a, b] = [Number(low), Number(high)], apart = b - a;
    if (apart === 5) return { place: a + 2.5 + (a % 2 ? 5 : 0), apart };
    return apart < 5 ? { place: a + apart / 2, apart } : { place: b + (10 - apart) / 2, apart: 10 - apart };
  }

  // Dots packed like the seeds of a sunflower, `space` apart, around the middle.
  function seeds(many, space) {
    const dots = Array.from({ length: many }, (_, i) => {
      const far = space * Math.sqrt((i + 0.5) / Math.PI), turn = i * Math.PI * (3 - Math.sqrt(5));
      return [Math.cos(turn) * far, Math.sin(turn) * far];
    });
    const middle = [0, 1].map((side) => dots.reduce((sum, dot) => sum + dot[side], 0) / (many || 1));
    return dots.map(([x, y]) => [x - middle[0], y - middle[1]]);
  }

  function layout(model, width, height, rootId) {
    const small = width < 560, cx = width / 2, cy = height / 2, edge = small ? 20 : 30;
    const a = cx - edge, b = cy - edge, pos = new Map(), parentOf = new Map();
    const at = (place, far) => { const turn = 2 * Math.PI * place / 10 - Math.PI / 2; return { x: Math.cos(turn) * a * far, y: Math.sin(turn) * b * far }; };
    const put = (node, x, y, r, more) => pos.set(node.id, { x: cx + x, y: cy + y, angle: Math.atan2(y, x), r, ...more });
    const root = model.nodes.find((node) => node.id === rootId), ring = model.nodes.filter((node) => node.kind === 'answer');
    if (root) put(root, 0, 0, small ? 12 : 17);
    ring.forEach((node) => { const p = at(Number(node.label), 1); put(node, p.x, p.y, small ? 12 : 17); });

    // As large as they can be without touching each other, a digit or the question.
    const pairs = model.nodes.filter((node) => node.kind === 'pair').map((node) => {
      const { place, apart } = middleOf(node.between), size = Math.sqrt(Math.max(node.cases.length, model.web.most.get(node.id) || 0) / Math.PI);
      return { node, size, ...at(place, FAR[apart]) };
    });
    const fixed = [...pos.values()].map(({ x, y, r }) => ({ x: x - cx, y: y - cy, r })), least = small ? 4 : 6, gap = small ? 5 : 12;
    let space = small ? 5 : 7.5;
    pairs.forEach((one, index) => {
      for (const other of fixed) space = Math.min(space, (Math.hypot(one.x - other.x, one.y - other.y) - other.r - gap) / one.size);
      for (const other of pairs.slice(index + 1)) space = Math.min(space, (Math.hypot(one.x - other.x, one.y - other.y) - gap) / (one.size + other.size));
    });
    for (const { node, size, x, y } of pairs) {
      const r = Math.max(least, space * size);
      put(node, x, y, r);
      Object.assign(node, { space: Math.max(space, 1.5), dot: Math.max(space, 1.5) * 0.37, halves: halvesOf(node, Math.max(space, 1.5), at) });
      // The pages with its lines hang at its upper right edge.
      node.words.forEach((line, index) => {
        const turn = -0.95 + index * Math.max(0.55, 17 / (r + 6));
        put(line, x + Math.cos(turn) * (r + 6), y + Math.sin(turn) * (r + 6), small ? 5 : 7);
      });
    }
    if (!small) nameThem(pairs.map(({ node }) => node), pos);
    for (const node of model.nodes) {
      const spot = pos.get(node.id);
      Object.assign(node, { r: spot?.r || 0, halo: spot?.r || 0, lines: spot?.label ? [node.title] : [], plate: false, pictureSize: 0, labelWidth: 40, labelHeight: 17 });
      node.inside = node.id === rootId ? '?' : node.kind === 'answer' ? node.label : '';
      if (node.id !== rootId) parentOf.set(node.id, node.kind === 'line' ? node.pair.id : rootId);
    }
    return { rootId, parentOf, cx, cy, clearance: 0, pos, home: { k: 1, x: 0, y: 0 }, far: Math.max(a, b), web: true, rings: [{ rx: a, ry: b }], path };
  }

  // The name of a pair stands below it, or where that place is taken left or right of it. Above it hang the
  // pages, which a later step can add. The pairs with the most hard cases choose first. A name that finds no
  // free place is left to the pair's card.
  function nameThem(pairs, pos) {
    const w = 42, h = 15, balls = [...pos].map(([id, { x, y, r }]) => ({ id, x, y, r: r + 4 })), names = [];
    const free = (box, own) => names.every((one) => box.x + w <= one.x || one.x + w <= box.x || box.y + h <= one.y || one.y + h <= box.y)
      && balls.every(({ id, x, y, r }) => id === own || Math.hypot(Math.max(box.x - x, 0, x - box.x - w), Math.max(box.y - y, 0, y - box.y - h)) >= r);
    for (const node of bySize(pairs)) {
      const at = pos.get(node.id), far = at.r + 7;
      const places = [[-w / 2, far], [-far - w, -h / 2], [far, -h / 2]].map(([x, y]) => ({ x: at.x + x, y: at.y + y }));
      const box = places.find((one) => free(one, node.id));
      if (!box) continue;
      names.push(box);
      at.label = { x: box.x + w / 2 - at.x, y: box.y + 12 - at.y, anchor: 'middle', box: { x: box.x - at.x, y: box.y - at.y, w, h } };
    }
  }

  // The dots of a pair in two halves, each on the side of the digit that it shows.
  function halvesOf({ between: [low, high], cases }, space, at) {
    const [p, q] = [at(Number(low), 1), at(Number(high), 1)], far = Math.hypot(p.x - q.x, p.y - q.y) || 1, way = [(p.x - q.x) / far, (p.y - q.y) / far];
    const toLow = ([x, y]) => x * way[0] + y * way[1], dots = seeds(cases.length, space).sort((one, other) => toLow(other) - toLow(one));
    const many = cases.filter((one) => String(one.label) === low).length, seam = space * 0.3;
    return [dots.slice(0, many).map(([x, y]) => [x + way[0] * seam, y + way[1] * seam]), dots.slice(many).map(([x, y]) => [x - way[0] * seam, y - way[1] * seam])];
  }

  // From a digit to the edge of a pair, so that the two links of a pair read as one arc through it.
  function path(link, a, b, { cx, cy }) {
    const f = (value) => Math.round(value * 10) / 10, [pair, digit] = a.kind === 'pair' ? [a, b] : [b, a];
    if (link.tone === 'is-bare') return `M${f(a.x)},${f(a.y)}L${f(b.x)},${f(b.y)}`;
    let [x, y] = [-(pair.y - cy), pair.x - cx];
    const far = Math.hypot(x, y) || 1, side = Math.sign(x * (digit.x - pair.x) + y * (digit.y - pair.y)) || 1, way = Math.hypot(digit.x - pair.x, digit.y - pair.y);
    [x, y] = [side * x / far, side * y / far];
    const [end, bend] = [pair.r + 5, pair.r + 5 + way * 0.42];
    return `M${f(digit.x)},${f(digit.y)}Q${f(pair.x + x * bend)},${f(pair.y + y * bend)} ${f(pair.x + x * end)},${f(pair.y + y * end)}`;
  }

  // ---- drawing --------------------------------------------------------------------

  const f1 = (value) => Math.round(value * 10) / 10;
  const dotsPath = (dots) => dots.map(([x, y]) => `M${f1(x)},${f1(y)}h0`).join('');
  const circle = (r) => `M${-r},0A${r},${r} 0 1,0 ${r},0A${r},${r} 0 1,0 ${-r},0Z`;

  // The dots of a pair on a faint plate, and a small page for a line in words.
  function paint(group, node) {
    const body = group.select('.policy-node-body');
    if (node.kind === 'pair') {
      const r = f1(node.r + 4);
      group.select('.policy-node-shape').attr('d', circle(r));
      group.select('.policy-node-hit').attr('r', Math.max(14, r + 2));
      group.selectAll('.policy-node-halo,.policy-node-focus').attr('r', r + 3);
      const half = body.selectAll('path.pair-dots').data(node.halves);
      half.enter().append('path').attr('class', (_, index) => `pair-dots side-${index}`).merge(half)
        .attr('d', dotsPath).attr('stroke-width', f1(node.dot * 2));
      group.classed('has-news', node.words.some((line) => line.isNew));
    }
    if (node.kind === 'line') {
      const w = node.r * 0.82, h = node.r;
      group.select('.policy-node-shape').attr('d', `M${-w},${-h}H${w}V${h}H${-w}Z`);
      group.select('.policy-node-hit').attr('r', node.r + 4);
      group.selectAll('.policy-node-halo,.policy-node-focus').attr('r', node.r + 5);
      if (body.select('.pair-text').empty()) body.append('path').attr('class', 'pair-text');
      body.select('.pair-text').attr('d', [-0.45, 0, 0.45].map((y, index) => `M${f1(-w * 0.55)},${f1(y * h)}H${f1(w * (index === 2 ? 0.1 : 0.55))}`).join(''));
    }
  }

  // ---- words ----------------------------------------------------------------------

  const casesOf = (node) => plural(node.cases.length, 'hard case');
  const linesOf = (node) => (node.words.length ? `, ${node.words.length === 1 ? 'a line' : `${count(node.words.length)} lines`} in words` : '');
  const bySize = (nodes) => [...nodes].sort((a, b) => b.cases.length - a.cases.length || a.id.localeCompare(b.id));
  const pairsIn = (model) => model.nodes.filter((node) => node.kind === 'pair');
  const tile = ({ src, label }) => `<li><img src="${pictureUrl(src)}" alt="${esc(`A handwritten ${label}`)}" loading="lazy" decoding="async"></li>`;
  const tiles = (cases) => `<ul class="web-tiles pair-tiles">${cases.map(tile).join('')}</ul>`;
  const record = (node) => `<p><button type="button" class="web-more" data-whole-record="${esc(node.id)}">Its file, iteration and links <span aria-hidden="true">→</span></button></p>`;

  // The labeled digits of one side: the first ones, and the rest in a fold.
  function sideHtml(node, label) {
    const cases = node.cases.filter((one) => String(one.label) === label);
    if (!cases.length) return `<p class="muted">None of them is ${an(label)} ${esc(label)}.</p>`;
    const rest = cases.slice(FIRST);
    return `<h4>${count(cases.length)} ${cases.length === 1 ? 'is' : 'are'} ${an(label)} ${esc(label)}</h4>${tiles(cases.slice(0, FIRST))}
      ${rest.length ? `<details class="pair-more"><summary>${count(rest.length)} more</summary>${tiles(rest)}</details>` : ''}`;
  }

  // The side panel for a pair, a line or a digit. The words of a line come from its file.
  function card(model, id) {
    const node = model?.nodes.find((one) => one.id === id);
    if (node?.kind === 'pair') {
      const [low, high] = node.between;
      return { name: 'Pair of digits', tone: 'shown-1', html: `<div class="web-card"><h3>${esc(node.title)}</h3>
        <p>On ${plural(node.cases.length, 'training digit')} that ${node.cases.length === 1 ? 'is' : 'are'} ${an(low)} ${esc(low)} or ${an(high)} ${esc(high)}, the model was in doubt between the two. When a new digit is in the same doubt, the model is asked again, next to the labeled digits of both answers that look most like it. They are picked from all training digits, not only from the ones below.</p>
        ${node.words.length ? `<h4>${node.words.length === 1 ? 'A line' : `${count(node.words.length)} lines`} in words, read each time</h4><ol class="pair-lines">${node.words.map((line) => `<li data-rule-words="${esc(line.id)}"></li>`).join('')}</ol>` : ''}
        ${sideHtml(node, low)}${sideHtml(node, high)}${record(node)}</div>` };
    }
    if (node?.kind === 'line') return { name: 'Line in words', tone: 'shown-3', html: `<div class="web-card"><h3>For ${esc(node.pair.title)}</h3>
        <p data-rule-words="${esc(id)}"></p><p>The model reads this line whenever a digit is in doubt between the two.</p>
        <p class="web-chips"><button type="button" class="web-chip shown-1" data-node-id="${esc(node.pair.id)}"><i aria-hidden="true"></i>${esc(node.pair.title)}: ${casesOf(node.pair)}</button></p>${record(node)}</div>` };
    if (node?.kind !== 'answer') return null;
    const pairs = bySize(pairsIn(model).filter((one) => one.between.includes(node.label)));
    return { name: 'Answer', tone: 'shown-answer', html: `<div class="web-card"><h3>The answer ${esc(node.label)}</h3>
      ${pairs.length ? `<p>The hard cases between ${an(node.label)} ${esc(node.label)} and another digit, the pair with the most first:</p>${listHtml(pairs)}` : `<p>No doubt between ${an(node.label)} ${esc(node.label)} and another digit is on record in this step.</p>`}</div>` };
  }
  const listHtml = (pairs) => `<ol class="pair-list">${pairs.map((node) => `<li><button type="button" data-node-id="${esc(node.id)}">${esc(node.title)}</button><span>${casesOf(node)}${linesOf(node)}</span></li>`).join('')}</ol>`;

  // The small card beside the pointer.
  const tip = (node) => `<p class="pgx-card-title">${node.kind === 'pair' ? `${esc(node.title)}: ${casesOf(node)}${linesOf(node)}`
    : node.kind === 'line' ? `A line in words for ${esc(node.pair.title)}` : `The answer ${esc(node.label)}`}</p>`;

  // What stands under the drawing: what this step of the run added.
  function note(model, list, at) {
    const pairs = pairsIn(model), lines = model.nodes.filter((node) => node.kind === 'line'), sum = (nodes) => nodes.reduce((all, node) => all + node.cases.length, 0);
    if (!pairs.length) return '<b>The simple question.</b> Ten answers are possible, and nothing is learned yet.';
    const step = at > 0 ? `<b>Step ${at} of ${list.length - 1}.</b> ` : '', fresh = lines.filter((node) => node.isNew), names = [...new Set(fresh.map((node) => node.pair.title))];
    if (at > 0 && fresh.length) return `${step}The run added ${fresh.length === 1 ? 'a line' : plural(fresh.length, 'line')} in words, for ${names.length > 4 ? `${count(names.length)} pairs of digits` : listOf(names.map(esc))}.`;
    return `${step}A digit in doubt between two answers is asked again. ${at > 0 ? 'The run added' : 'Here are'} ${plural(sum(pairs), 'hard case')} for ${plural(pairs.length, 'pair')} of digits${lines.length ? ` and ${plural(lines.length, 'line')} in words` : ''}.`;
  }
  // The pair with the most hard cases, opened with its card.
  function exampleLink(model) {
    const [pair] = bySize(pairsIn(model));
    return pair ? ` <button type="button" class="grow-example" data-example-digit="${esc(pair.id)}">See the hard cases of ${esc(pair.title)} <span aria-hidden="true">→</span></button>` : '';
  }
  const KEYS = '<span><i class="is-case"></i>a labeled digit from training that was in doubt, on the side of its right answer</span><span><i class="is-page"></i>a line in words</span><span>The wider a link, the more hard cases.</span>';

  // With a line, its pair and the pair's two digits are lit too.
  function reach(model, id) {
    const node = model.nodes.find((one) => one.id === id);
    if (node?.kind !== 'line') return [new Set(), []];
    const links = model.links.filter((link) => [link.sourceId, link.targetId].includes(node.pair.id));
    return [new Set(links.map((link) => link.key)), [node.pair.id, ...links.flatMap((link) => [link.sourceId, link.targetId])]];
  }

  // The side panel while nothing is chosen: the question, and the pairs with the most hard cases first.
  function panel(model, question) {
    const pairs = bySize(pairsIn(model)), rest = pairs.slice(LISTED), lines = pairs.some((node) => node.words.length);
    return `<div class="policy-rules web-card web-steps"><h3>${pairs.length ? 'Where the model was in doubt' : 'What the model learned'}</h3>
      <p class="policy-rules-question">${esc(question || '')}</p>
      ${pairs.length ? `<p>A digit is in doubt when the labeled digit that looks most like it has another label than the model’s answer. Then the model is asked again, next to the labeled digits of both answers that look most like it${lines ? ', and with the lines in words for that pair' : ''}.</p>
      ${listHtml(pairs.slice(0, LISTED))}${rest.length ? `<details class="pair-more"><summary>${plural(rest.length, 'more pair')}</summary>${listHtml(rest)}</details>` : ''}
      <p class="muted">Choose a pair to see its digits${lines ? ' and its lines' : ''}.</p>` : '<p class="muted">Nothing yet. The model gets only this question.</p>'}</div>`;
  }

  window.rushPairWeb = { name: 'pairs', LINKS, KEYS, weave, extend, layout, paint, card, tip, note, panel, reach, exampleLink };
})();
