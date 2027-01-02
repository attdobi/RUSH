// Run history: the baseline runs. Every model out of the box reads the same images with one simple question, before
// any graph or tree. This part shows what a model gets and what it sends back, every model in one chart, and one entry
// for each run. The counts come from baseline-runs.json. It names no image. The one digit it shows is in the public
// sample, with the answer each model gave to it.
(() => {
  'use strict';
  const DIRECTIONS = Array.from({ length: 16 }, (_, i) => [Math.cos(i * Math.PI / 8), Math.sin(i * Math.PI / 8)]);
  const DISTANCES = [10, 16, 24, 34, 46, 60, 76, 94], LINE = 15;
  const meet = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  // A name that had to move away is joined to its point by a thin line, from the point to the nearest edge of the name.
  const leader = (p, b) => ({ x0: p.x, y0: p.y, x1: Math.min(b.x1, Math.max(b.x0, p.x)), y1: Math.min(b.y1 - 3, Math.max(b.y0 + 3, p.y)) });
  const length = (l) => Math.hypot(l.x1 - l.x0, l.y1 - l.y0);
  const side = (l, x, y) => (l.x1 - l.x0) * (y - l.y0) - (l.y1 - l.y0) * (x - l.x0);
  const cross = (a, b) => side(a, b.x0, b.y0) * side(a, b.x1, b.y1) < 0 && side(b, a.x0, a.y0) * side(b, a.x1, a.y1) < 0;
  const through = (l, b) => { for (let i = 1; i < 12; i += 1) { const x = l.x0 + (l.x1 - l.x0) * i / 12, y = l.y0 + (l.y1 - l.y0) * i / 12; if (x > b.x0 && x < b.x1 && y > b.y0 && y < b.y1) return true; } return false; };
  // A point is a measurement and never moves. Its name takes the nearest place that is free of other names and points,
  // and looks again when the others have their places. Who chooses first decides how well the others fit. So the most
  // crowded points begin, and if that leaves names in each other's way, other orders are tried and the best one stays.
  function place(points, box) {
    const dots = points.map((p) => ({ x0: p.x - 7, x1: p.x + 7, y0: p.y - 7, y1: p.y + 7 })), all = points.map((_, i) => i);
    let at = [];
    const boxAt = (p, [ux, uy], near) => {
      const d = near + (p.wide || 0), x = p.x + ux * d, y = p.y + uy * d, x0 = ux > 0.3 ? x : ux < -0.3 ? x - p.width : x - p.width / 2, y0 = uy > 0.3 ? y : uy < -0.3 ? y - LINE : y - LINE / 2;
      return { x0, x1: x0 + p.width, y0, y1: y0 + LINE };
    };
    const cost = (i, b, d, most = Infinity) => {
      if (b.x0 < box.x0 || b.x1 > box.x1 || b.y0 < box.y0 || b.y1 > box.y1) return Infinity;
      const line = leader(points[i], b), drawn = length(line) > 12;
      let sum = d;
      for (let k = 0; k < points.length && sum < most; k += 1) {
        const same = Math.hypot(points[k].x - points[i].x, points[k].y - points[i].y) < 7;
        if (meet(b, dots[k])) sum += 300;
        if (drawn && !same && through(line, dots[k])) sum += 60;
        if (k === i || !at[k]) continue;
        if (meet(b, at[k])) sum += 400;
        if (drawn && through(line, at[k])) sum += 150;
        const other = leader(points[k], at[k]);
        if (length(other) > 12 && (through(other, b) || (drawn && !same && cross(line, other)))) sum += 120;
      }
      return sum;
    };
    const near = points.map((p) => points.filter((o) => Math.hypot(o.x - p.x, o.y - p.y) < 45).length);
    let found = null;
    for (const first of [(a, b) => near[b] - near[a] || a - b, (a, b) => points[a].y - points[b].y, (a, b) => points[b].y - points[a].y, (a, b) => points[a].x - points[b].x]) {
      at = points.map(() => null);
      const order = [...all].sort(first);
      for (let pass = 0; pass < 5; pass += 1) {
        for (const i of order) {
          let best = null;
          for (const d of DISTANCES) DIRECTIONS.forEach((u, turn) => {
            const b = boxAt(points[i], u, d), c = cost(i, b, d, best?.c) + (turn % 4 ? 3 : 0);
            if (c < Infinity && (!best || c < best.c)) best = { c, b };
          });
          if (best) at[i] = best.b;
        }
      }
      const wrong = all.reduce((sum, i) => sum + (at[i] ? cost(i, at[i], 0) : 1000), 0);
      if (!found || wrong < found.wrong) found = { wrong, at };
      if (!wrong) break;
    }
    return found.at.map((b, i) => (b ? { ...b, line: length(leader(points[i], b)) > 12 ? leader(points[i], b) : null } : null));
  }
  // Recall goes up and the false positive rate goes right, so better is up and to the left. Of photos some models flag
  // none and some flag half. Their lower axis is stretched near 0 and shows the real percentages.
  const stretch = (fpr) => Math.log1p(fpr * 100);
  function axes(rows, photos) {
    if (photos) {
      const top = Math.max(...rows.map((r) => r.fpr)), ticks = [0, 0.01, 0.03, 0.1, 0.3, 1].filter((t, i, all) => t <= top || all[i - 1] < top), end = stretch(Math.max(top * 1.15, ticks.at(-1) <= top * 1.15 ? ticks.at(-1) : 0));
      return { x: (v) => stretch(v) / end, y: (v) => v, xs: ticks.filter((t) => stretch(t) <= end), ys: [0, 0.2, 0.4, 0.6, 0.8, 1] };
    }
    const low = Math.floor((Math.min(...rows.map((r) => r.recall)) - 0.004) * 50) / 50, far = Math.max(...rows.map((r) => r.fpr)) * 1.1, step = far > 0.012 ? 0.005 : 0.002;
    return { x: (v) => v / far, y: (v) => (v - low) / (1 - low), xs: Array.from({ length: Math.floor(far / step + 1e-9) + 1 }, (_, i) => i * step), ys: Array.from({ length: Math.round((1 - low) / 0.02) + 1 }, (_, i) => low + i * 0.02) };
  }
  // What kind of point a run is. Its colour says where the model runs, its shape how it answered.
  const kindOf = (run, model) => (model.answers === 'choice' ? 'choice' : !run.thinking || run.thinking === 'off' ? 'off' : 'low');
  const mark = (kind, x, y, r = 6.5) => (kind === 'choice' ? `<path class="base-dot is-choice" d="M${x},${y - r - 1}l${r + 1},${r + 1}l${-r - 1},${r + 1}l${-r - 1},${-r - 1}z"/>`
    : `<circle class="base-dot is-${kind}" cx="${x}" cy="${y}" r="${kind === 'low' ? r - 1 : r}"/>`);
  // The transparent touch areas overlap on small screens. Resolve against the
  // drawn centres, independent of which circle the browser painted last.
  function nearestMarker(event, markers) {
    const point = event.target.closest?.('.base-point');
    if (!point || event.target.closest('.base-name') || (event.type === 'click' && !event.detail)) return point?.dataset.run;
    const svg = point.ownerSVGElement, matrix = svg.getScreenCTM();
    if (!matrix) return point.dataset.run;
    const cursor = svg.createSVGPoint();
    cursor.x = event.clientX;
    cursor.y = event.clientY;
    const { x, y } = cursor.matrixTransform(matrix.inverse());
    let best = Infinity, key = point.dataset.run;
    for (const marker of markers) {
      const distance = Math.hypot(x - marker.x, y - marker.y);
      if (distance < best) { best = distance; key = marker.key; }
    }
    return key;
  }
  const tests = { place, axes, kindOf, stretch, nearestMarker };
  if (typeof module !== 'undefined') module.exports = tests;
  if (typeof window === 'undefined') return;

  const host = document.getElementById('baselineRuns');
  const demo = window.rushActiveDemo?.();
  if (!host || !['genai', 'mnist'].includes(demo?.id) || window.rushArchive || window.rushSideTest) return;
  const area = demo.policyGraph.area, photos = area === 'Generative_AI', src = document.currentScript.src;
  const { esc, count, ends, pct, plural, beside, range, caution } = window.rushStudyFormat;
  const published = beside('baseline-runs.json', src);
  const images = photos ? 'pictures' : 'digits', SET = photos ? 'GenAI' : 'MNIST';
  const money = (usd) => `$${Number(usd).toFixed(usd > 0 && usd < 0.095 ? 3 : 2)}`;
  const list = (words) => [words.slice(0, -1).join(', '), words.at(-1)].filter(Boolean).join(' and ');
  const date = (day) => new Date(`${day}T12:00:00`).toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' });
  const THINKING = { off: 'thinking off', low: 'thinking on low', default: 'thinking on the provider’s default' };
  const inWords = (n) => ['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten'][n] ?? count(n);
  const nameOf = (data, run) => data.models[run.model].name;
  const keyOf = (run) => `${run.model}${run.beside ? `-${run.thinking}` : ''}`;
  const SHORT = { ...THINKING, default: 'default thinking' };
  const counted = (run) => (photos ? `${count(run.found)} of ${count(run.ai)} AI pictures found, ${count(run.flagged)} of ${count(run.real)} real photos flagged` : `${count(run.right)} of ${count(run.images)} right`);
  const rates = (run) => `recall ${pct(run.recall)}, FPR ${pct(run.fpr)}`;
  // The best of a list. Models with the same count share that place.
  const best = (data, runs) => { const all = runs.filter((run) => counted(run) === counted(runs[0])); return { all, names: esc(list(all.map((run) => nameOf(data, run)))), counts: `${all.length > 1 ? 'each ' : ''}${counted(runs[0])}` }; };
  // What the same model would get on other images like these, 95 times in 100. Of the digits all ten kinds count together.
  const between = (part, all) => range(part, all).map((v) => pct(v)).join(' to ');
  // A model that writes gives a confidence score and a reason. One that picks gives a probability and no reason.
  const answer = ({ label, conf_score: sure, reasoning }) => `<b>${esc(label)}</b>, ${reasoning ? 'confidence' : 'probability'} ${Number(sure).toFixed(2)}, ${reasoning ? `“${esc(reasoning)}”` : 'no reason'}`;

  // What a model gets and what it sends back, in the exact words of the request.
  function requestHtml(data) {
    const { instruction, question, picture, differs } = data.areas[area], pickers = Object.values(data.models).filter((m) => m.answers === 'choice').map((m) => m.short || m.name);
    const fields = [['label', 'The label', photos ? '<code>gen_ai</code> for AI-made or <code>not_gen_ai</code> for a real photo' : 'One digit, 0 to 9'],
      ['conf_score', 'The confidence score', 'A number from 0 to 1, how sure the model is of its label'], ['reasoning', 'The reason', `One cue it can see in the image, at most ${data.request.reason_tokens} tokens`]];
    return `<section class="base-ask" aria-labelledby="baseAsk"><h4 id="baseAsk">The simple baseline prompt</h4>
      <div class="base-cards">
        <div class="base-card"><h5>What every model gets</h5>
          <figure><img src="${new URL(picture.src + new URL(src).search, src)}" alt="${esc(picture.alt)}" width="${picture.px}" height="${picture.px}" loading="lazy" decoding="async"><figcaption>One image, ${picture.px} × ${picture.px} pixels</figcaption></figure>
          <blockquote>${esc(question)}</blockquote>
          <p class="base-before">Before the image stands this instruction, the same for every image:</p><p class="base-words">${esc(instruction)}</p><p class="base-before">It names a knowledge graph because runs with a graph get the same words. A baseline run has none.</p></div>
        <div class="base-card"><h5>What it sends back</h5>
          <pre tabindex="0" aria-label="An example of the answer">{"items": [{
  "image_id": "img001",
  <b>"label"</b>: "${esc(picture.label)}",
  <b>"conf_score"</b>: ${picture.conf_score},
  <b>"reasoning"</b>: "${esc(picture.reasoning)}"
}]}</pre><p class="base-before">${picture.answered_by ? `What ${esc(data.models[picture.answered_by].name)} really sent back for this digit.` : 'An example of the form, not a model’s own answer.'}</p>
          <dl>${fields.map(([key, name, what]) => `<div><dt>${name} <code>${key}</code></dt><dd>${what}</dd></div>`).join('')}</dl></div>
      </div>
      <ul class="base-rules"><li><b>The image comes before the question.</b> The order is the same for every model.</li>
        <li><b>One image in each request, one answer.</b> An answer counts when it is complete, with a reason of at most ${data.request.reason_tokens} tokens. If it isn’t, the model is asked once more. What is still missing then counts as wrong.</li>
        <li><b>Thinking is off or low.</b> Each run below says which.</li>
        <li><b>${inWords(pickers.length)} models pick from a list.</b> ${esc(list(pickers))} get the same image and the same question with ${photos ? '“yes” and “no”' : 'the ten digits'} to choose from. They return how likely each choice is and give no reason.</li></ul>
      <details class="base-differs"><summary>What can’t be the same for every model</summary><ul>${differs.map((line) => `<li>${esc(line)}</li>`).join('')}</ul></details></section>`;
  }

  function chartSvg(data, rows, width) {
    const phone = width < 560, height = phone ? (photos ? 430 : 480) : 470, box = { x0: phone ? 54 : 66, x1: width - 8, y0: 30, y1: height - (phone ? 50 : 54) }, scale = axes(rows, photos), f = (n) => Math.round(n * 10) / 10;
    const pen = document.createElement('canvas').getContext?.('2d');
    if (pen) pen.font = `600 13px ${getComputedStyle(host).fontFamily}`;
    const X = (v) => box.x0 + scale.x(v) * (box.x1 - box.x0), Y = (v) => box.y1 - scale.y(v) * (box.y1 - box.y0);
    const long = (words) => pen?.measureText(words).width || words.length * 6.9;
    const points = rows.map((run) => {
      const model = data.models[run.model];
      return { run, model, name: model.short || model.name, x: X(run.fpr), y: Y(run.recall) };
    });
    // Models with the same counts share one place. There the one behind is drawn larger, and their names stand in a row.
    const spots = [];
    for (const p of points) {
      const spot = spots.find((s) => Math.hypot(s.x - p.x, s.y - p.y) < 3);
      if (spot) spot.all.push(p);
      else spots.push({ x: p.x, y: p.y, all: [p] });
    }
    for (const spot of spots) {
      const { all } = spot, back = [...all].sort((a, b) => (kindOf(b.run, b.model) === 'choice') - (kindOf(a.run, a.model) === 'choice'));
      let end = 0;
      all.forEach((p, i) => { p.words = `${p.name}${i < all.length - 1 ? ',' : ''}`; p.left = end; p.size = 6.5 + 4.5 * (all.length - 1 - back.indexOf(p)); end += long(`${p.words} `); });
      Object.assign(spot, { width: Math.ceil(end - long(' ')) + 4, wide: 4.5 * (all.length - 1) });
    }
    const names = place(spots, { x0: box.x0 + 2, x1: width - 1, y0: box.y0 - 6, y1: box.y1 - 2 });
    const grid = scale.xs.map((t) => `<line class="base-grid${t ? '' : ' is-zero'}" x1="${f(X(t))}" x2="${f(X(t))}" y1="${box.y0}" y2="${box.y1}"/><text class="base-tick" x="${f(X(t))}" y="${box.y1 + 19}" text-anchor="${X(t) > width - 20 ? 'end' : 'middle'}">${pct(t)}</text>`).join('')
      + scale.ys.map((t) => `<line class="base-grid" x1="${box.x0}" x2="${box.x1}" y1="${f(Y(t))}" y2="${f(Y(t))}"/><text class="base-tick" x="${box.x0 - 8}" y="${f(Y(t) + 4.5)}" text-anchor="end">${pct(t)}</text>`).join('');
    const lines = names.map((n) => (n?.line ? `<line class="base-lead" x1="${f(n.line.x0)}" y1="${f(n.line.y0)}" x2="${f(n.line.x1)}" y2="${f(n.line.y1)}"/>` : '')).join('');
    const named = (p, name) => (name ? `<text class="base-name" x="${f(name.x0 + 2 + p.left)}" y="${f(name.y0 + 12)}">${esc(p.words)}</text>` : '');
    const marks = spots.flatMap(({ all }, i) => all.map((p) => [p.size, `<g class="base-point is-${p.model.where}" data-run="${esc(keyOf(p.run))}" role="button" tabindex="0" aria-label="${esc(`${nameOf(data, p.run)}: ${rates(p.run)}`)}"><circle class="base-hit" cx="${f(p.x)}" cy="${f(p.y)}" r="15"/>${mark(kindOf(p.run, p.model), f(p.x), f(p.y), p.size)}${named(p, names[i])}</g>`])).sort(([a], [b]) => b - a).map(([, drawn]) => drawn).join('');
    return `<svg class="base-svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="group" aria-label="Recall and false positive rate of ${rows.length} models on the same ${count(data.areas[area].images.count)} ${images}">${grid}
      <text class="base-axis" x="${f((box.x0 + box.x1) / 2)}" y="${height - 6}" text-anchor="middle">${photos && phone ? 'FPR · lower is better · stretched near 0' : 'False positive rate · lower is better' + (photos ? ' · stretched near 0' : '')}</text>
      <text class="base-axis" transform="translate(${phone ? 11 : 14} ${f((box.y0 + box.y1) / 2)}) rotate(-90)" text-anchor="middle">Recall · higher is better</text>
      <text class="base-better" x="${box.x0}" y="16">↖ better</text>${lines}${marks}</svg>`;
  }
  const KEYS = { off: 'writes the JSON, thinking off', low: 'writes the JSON, thinking on low or at its default', choice: 'picks from a list' };
  function legendHtml(data, rows) {
    const kinds = [...new Set(rows.map((r) => kindOf(r, data.models[r.model])))], places = [...new Set(rows.map((r) => data.models[r.model].where))];
    return `<p class="base-key">${['api', 'cards'].filter((w) => places.includes(w)).map((w) => `<span><i class="is-${w}"></i>${w === 'api' ? 'paid, by API' : 'free, on our own two cards'}</span>`).join('')}${
      ['off', 'low', 'choice'].filter((k) => kinds.includes(k)).map((k) => `<span><svg viewBox="0 0 16 16" aria-hidden="true">${mark(k, 8, 8, 5.5)}</svg>${KEYS[k]}</span>`).join('')}</p>`;
  }

  // One run in the list. Best first: the most right answers, for pictures the two kinds weigh the same.
  function rowHtml(data, run) {
    const model = data.models[run.model], key = keyOf(run), { whole, tokens, no_answer: none = {}, first_answers: first, asked_again: again } = run;
    const says = { cut_off: 'cut off while it was thinking', long_reason: `with a reason over ${data.request.reason_tokens} tokens`, unreadable: 'not readable', refused: 'refused by the provider', no_reply: 'without a reply' };
    const thought = Math.round(tokens?.thinking || 0);
    const facts = [
      ['When', `${date(run.day)}${run.closed ? `, done at ${run.closed} Pacific time` : ''}`],
      ['How', [model.where === 'api' ? `${model.by ? `${esc(model.by)}’s ` : ''}API, one request for each image` : `On our own two RTX 3090 cards, ${esc(run.loaded)}`, model.answers === 'choice' ? 'picks from a list' : THINKING[run.thinking]].join(', ')],
      ['Result', `${counted(run)}, ${rates(run)}`],
      ['95% range', photos ? `Recall ${between(run.found, run.ai)}, FPR ${between(run.flagged, run.real)}` : `Recall ${between(run.right, run.images)}`],
      !photos && run.by_class && ['By digit', `<span class="base-digits">${run.by_class.map((n, d) => `<span${n < 45 ? ' class="is-low"' : ''}><b>${d}</b>${n}</span>`).join('')}</span><small>right of 50 each</small>`],
      run.example && ['The digit above', answer(run.example)],
      whole && ['All it read', `${counted(whole)}, ${rates(whole)}${whole.no_answer ? `. ${count(whole.no_answer)} without an answer, counted as wrong` : ''}`],
      tokens?.in && ['Tokens', `${count(Math.round(tokens.in))} in, ${count(Math.round(tokens.out))} out${thought ? `, ${count(thought)} of them for thinking` : ''}, on average`],
      (run.seconds || run.per_second) && ['Speed', [run.seconds && `${run.seconds} seconds for an answer, the median`, run.per_second && `${run.per_second} ${images} a second${run.at_once ? `, ${inWords(run.at_once).toLowerCase()} requests at once` : ''}`].filter(Boolean).join('. ')],
      ['Cost', model.where === 'api' ? `${money(run.cost_usd)} for this run, ${money(run.per_1000_usd)} for 1,000 ${images}` : 'No bill, only the power of our own cards'],
      again && ['Asked once more', `${plural(again, photos ? 'picture' : 'digit')}, because the first answer wasn’t complete`],
      ...Object.entries(none).map(([kind, n]) => ['Without an answer', `${count(n)} ${says[kind]}, counted as wrong`]),
      first && [none.refused ? 'Without the refused picture' : 'First answers alone', `${counted(first)}, ${rates(first)}`],
      run.note && ['Note', esc(run.note)]
    ].filter(Boolean);
    return `<details class="base-run is-${model.where}" id="baseline-${esc(key)}" data-run="${esc(key)}"><summary>
        <span class="base-run-name"><b>${esc(nameOf(data, run))}</b><small>${model.where === 'api' ? 'API' : 'Our cards'}, ${model.answers === 'choice' ? 'picks from a list' : SHORT[run.thinking]}${run.beside ? ', not in the chart' : ''}</small></span>
        <span class="base-run-rate"><b>${pct(run.recall)}</b></span><span class="base-run-rate"><b>${pct(run.fpr)}</b></span>
        <span class="base-run-side">${model.where === 'api' ? money(run.per_1000_usd) : '$0'}</span><span class="base-run-side">${run.per_second ?? '—'}</span></summary>
      <dl>${facts.map(([name, what]) => `<div><dt>${name}</dt><dd>${what}</dd></div>`).join('')}</dl></details>`;
  }

  // An address can name this part or one of its runs. The browser looked for it before it was here, and parts above it
  // still come in and push it down. So the page goes there again with each of them, until the reader does something.
  function stayAt(el) {
    if (!el || !window.ResizeObserver) return;
    const again = new ResizeObserver(() => el.scrollIntoView({ block: 'start' })), stop = () => again.disconnect();
    again.observe(document.body);
    for (const act of ['wheel', 'touchstart', 'pointerdown', 'keydown']) window.addEventListener(act, stop, { once: true, passive: true });
    window.setTimeout(stop, 5000);
  }

  function show(data) {
    const { runs, images: set, history, caution: warned } = data.areas[area], rows = runs.filter((r) => !r.beside), first = best(data, rows), free = best(data, rows.filter((r) => data.models[r.model].where === 'cards'));
    const lead = warned
      ? `They found between ${ends(rows.map((r) => r.found)).join(' and ')} of the ${set.ai} AI pictures and flagged between ${ends(rows.map((r) => r.flagged)).join(' and ')} of the ${set.real} real photos.`
      : `The best: ${first.names}, ${first.counts}.${first.all.includes(free.all[0]) ? '' : ` The best on our own cards: ${free.names}, ${free.counts}.`}`;
    const extras = runs.filter((r) => r.beside).map((r) => `${esc(nameOf(data, r))} with ${SHORT[r.thinking]}`);
    host.innerHTML = `<header><h3 id="baselineRunsTitle">Baseline runs</h3>
        <p>Every model out of the box, with one image and one simple question. No rules, no examples, no graph and no tree. Every graph and every tree is measured against these runs.</p></header>
      ${requestHtml(data)}
      <section class="base-chart" aria-labelledby="baseChart"><h4 id="baseChart">${SET}: every model out of the box</h4>
        <p>${rows.length} models on ${esc(set.what)}. ${lead}</p>${warned ? caution(warned) : ''}${legendHtml(data, rows)}
        <div class="base-plot"></div><p class="base-picked" role="status"></p>
        <p class="base-chance">${photos ? 'One detection or false alarm changes its rate by 0.5 percentage points.' : 'One digit changes accuracy by 0.2 percentage points.'} Each run shows a 95% interval. To compare two models, check which images only one of them got right.</p></section>
      <section class="base-list" aria-labelledby="baseList"><h4 id="baseList">${plural(runs.length, 'run')}, best first</h4>
        <p>${extras.length ? `The chart shows ${rows.length} models. This list also includes ${list(extras)}. ` : ''}${photos ? 'The order is recall minus FPR. ' : ''}Open a run for its date, settings, tokens, speed and cost. On our own cards there is no bill, only power.</p>
        <div class="base-runs"><p class="base-head" aria-hidden="true"><span>Model</span><span>Recall</span><span>FPR</span><span>Price of 1,000</span><span>${photos ? 'Pictures' : 'Digits'} a second</span></p>${runs.map((run) => rowHtml(data, run)).join('')}</div>
        <p class="base-more">The same runs with every count: <a href="${esc(history)}" target="_blank" rel="noopener">RUSH Research&nbsp;↗</a></p></section>`;
    host.hidden = false;
    const plot = host.querySelector('.base-plot'), line = host.querySelector('.base-picked');
    let picked = keyOf(rows[0]), drawn = 0, markers = [];
    const pick = (key) => {
      const run = rows.find((r) => keyOf(r) === key);
      if (!run) return;
      picked = key;
      for (const el of plot.querySelectorAll('.base-point')) el.classList.toggle('is-picked', el.dataset.run === key);
      const tied = rows.filter((other) => other !== run && counted(other) === counted(run));
      const choices = tied.map((r) => `<button type="button" data-pick="${esc(keyOf(r))}">${esc(nameOf(data, r))}</button>`);
      line.innerHTML = `<b>${esc(nameOf(data, run))}</b> ${counted(run)}: ${rates(run)}. <a href="#baseline-${esc(key)}">Open this run ↓</a>${choices.length ? `<span class="base-tied">Tied with ${choices.join(' ')}</span>` : ''}`;
    };
    const draw = () => {
      const width = Math.floor(plot.clientWidth);
      if (!width || width === drawn) return;
      drawn = width;
      const used = plot.contains(document.activeElement) ? document.activeElement.dataset.run : '';
      plot.innerHTML = chartSvg(data, rows, width);
      markers = Array.from(plot.querySelectorAll('.base-hit'), (dot) => ({
        key: dot.parentNode.dataset.run, x: dot.cx.baseVal.value, y: dot.cy.baseVal.value
      }));
      pick(picked);
      if (used) plot.querySelector(`[data-run="${CSS.escape(used)}"]`)?.focus({ preventScroll: true });
    };
    const open = (key) => {
      const row = document.getElementById(`baseline-${key}`);
      if (!row) return;
      row.open = true;
      row.scrollIntoView({ block: 'start' });
      row.querySelector('summary').focus({ preventScroll: true });
    };
    const pointOf = (event) => event.target.closest?.('.base-point')?.dataset.run;
    plot.addEventListener('click', (event) => {
      const key = nearestMarker(event, markers);
      if (!key) return;
      pick(key);
      if (pointOf(event) !== key && plot.contains(document.activeElement)) plot.querySelector('.is-picked')?.focus({ preventScroll: true });
    });
    plot.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'mouse') return;
      const key = nearestMarker(event, markers);
      if (key && key !== picked) pick(key);
    });
    plot.addEventListener('focusin', (event) => { const key = pointOf(event); if (key) pick(key); });
    plot.addEventListener('keydown', (event) => { const key = pointOf(event); if (key && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); open(key); } });
    line.addEventListener('click', (event) => {
      const other = event.target.closest('[data-pick]');
      if (other) {
        pick(other.dataset.pick);
        line.querySelector('a').focus({ preventScroll: true });
        return;
      }
      const link = event.target.closest('a');
      if (link) { event.preventDefault(); open(link.hash.slice('#baseline-'.length)); }
    });
    draw();
    if (window.ResizeObserver) new ResizeObserver(draw).observe(plot);
    document.fonts?.ready?.then(() => { drawn = 0; draw(); });
    // The address can name one run when the page loads, and later too: a link on the Overview leads here on the same page.
    const arrive = () => {
      const { hash } = window.location, key = /^#baseline-([\w-]+)$/.exec(hash)?.[1];
      if (key) open(key);
      if (key || ['#baselineRuns', '#run-history'].includes(hash)) stayAt(document.getElementById(hash.slice(1)));
    };
    arrive();
    window.addEventListener('hashchange', arrive);
  }

  // The list of every run shows these runs in one line for our own cards and one for each paid run with its bill.
  window.rushBaselineRuns = published.then((data) => (data?.areas?.[area]?.sets || []).map((set) => {
    const runs = data.areas[area].runs.filter((r) => set.models.includes(r.model) && !r.beside), top = best(data, runs);
    const who = runs.length < 4 ? list(set.models.map((model) => data.models[model].name)) : `${inWords(runs.length)} ${set.where === 'api' ? 'paid models' : 'open models on our own two cards'}`;
    return {
      id: set.id, name: 'Baseline', started: set.started, cost: set.cost_usd, trained: false, spend: set.spend || null,
      setup: `${who}, out of the box, on the same ${count(data.areas[area].images.count)} ${images}`,
      result: `Best: <b>${top.names}</b>, ${top.counts} · <span>recall ${pct(runs[0].recall)}</span> · <span>FPR ${pct(runs[0].fpr)}</span>`,
      link: '<a href="#baselineRuns">See these runs ↑</a>'
    };
  }));
  published.then((data) => { if (data?.areas?.[area]?.runs.length) show(data); });
})();
