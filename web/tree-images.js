// The images beside a tree. A run records every answer of a validation image on its way through the tree.
// GET /api/tree-experiments/<run>/images/<version> serves them all, and with ?some=1 a few at each place.
// The card shows those few at once, and all of them when somebody asks. Without a version the address names
// the images behind each question that the run learned. tree-view.js draws the tree and passes in what is
// on screen (`host`). This file knows the images, and which one is open.
(() => {
  'use strict';
  const FIRST = 8;
  const MORE = 32;
  const keyOf = (row) => `${row.id} ${row.judge}`;
  const isWrong = (row) => row.label !== row.truth;
  const passes = (row, id) => row.leaf === id || row.leaf.startsWith(`${id}.`);
  // The answers at a question in the order of the page: yes and no, or the ten digits of the first question.
  const KNOWN = ['yes', 'no', '', 'unknown', 'right', 'wrong'];
  const place = (side) => KNOWN.indexOf(KNOWN.includes(side) ? side : '');
  const sidesOf = (sides) => Object.keys(sides).sort((a, b) => place(a) - place(b) || a.localeCompare(b, 'en', { numeric: true }));

  window.rushTreeImages = (host) => {
    const { esc, label, answer, number } = host;
    // {id, traced, sets, few, behind}. `sets`: version -> all its rows, `few`: version -> some at each place,
    // `behind`: '' -> the images behind each learned question. Until they are here: 'loading' or 'failed'.
    let run = null;
    let asked = false; // somebody wants to see all images of this run
    let shown = FIRST;
    let open = null; // {key, from}: the image, and the question or prediction it was chosen at
    const count = (n) => n.toLocaleString('en-US');
    const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;

    // A kept version and the check that kept it are the same tree, so either record will do.
    function traced() {
      const version = host.version();
      return (version?.traces || [version?.name]).find((name) => run?.traced.includes(name)) || null;
    }

    // What `store` holds under a name. The first call reads it.
    function get(store, name, address, made) {
      if (!store.has(name)) {
        const { id } = run;
        store.set(name, 'loading');
        window.rushApiGetJson(`/api/tree-experiments/${encodeURIComponent(id)}/images${address}`).then((reply) => store.set(name, made(reply)), () => store.set(name, 'failed'))
          .then(() => { if (run?.id === id && (!name || traced() === name)) host.changed(); });
      }
      return store.get(name);
    }

    // The images of the tree on screen: their rows, 'loading', 'failed', or null without a record.
    function rows() {
      const name = traced();
      return name && get(run.sets, name, `/${name}`, (reply) => reply.images.sort((a, b) => isWrong(b) - isWrong(a) || a.id.localeCompare(b.id)));
    }
    function few() {
      const name = traced();
      return name && get(run.few, name, `/${name}?some=1`, (reply) => reply);
    }
    // The images that the card shows at a place in the tree, one after the other.
    function listed(id) {
      if (asked) { const all = rows(); return Array.isArray(all) ? all.filter((row) => passes(row, id)) : []; }
      const some = few(), sides = some?.nodes?.[id] || {};
      return [...new Set(sidesOf(sides).flatMap((side) => sides[side].rows))].map((at) => some.rows[at]);
    }

    // An image stays open in another version of the tree, where the few can be others. All are read then.
    const isOpen = (row) => keyOf(row) === open.key;
    function around() {
      const some = listed(open.from);
      if (asked || some.some(isOpen) || typeof few() === 'string') return some;
      const all = rows();
      return Array.isArray(all) ? all.filter((row) => passes(row, open.from) || isOpen(row)) : [];
    }
    const openRow = () => (open && traced() && around().find(isOpen)) || null;

    const picture = (row, extra = '') => `<img src="/api/thumbnail?path=${encodeURIComponent(row.src)}" alt="" loading="lazy" decoding="async"${extra}>`;
    const short = (value) => window.rushStudyFormat?.label(value) || label(value);
    const said = (row) => (row.label === null ? 'No answer' : label(row.label));

    // An image to choose, with its right label under it. A wrong one has a red edge.
    const tile = (row, from, several) => `<li><button type="button" data-tv-image="${esc(keyOf(row))}" data-tv-from="${esc(from)}"${isWrong(row) ? ' class="is-wrong"' : ''}
          aria-label="${esc(`${row.id}. Its label is ${label(row.truth)}. The tree says ${said(row)}.${several ? ` Judge ${host.judge(row.judge)}.` : ''}`)}" title="${esc(`Label: ${label(row.truth)}. The tree says: ${said(row)}`)}">${picture(row)}</button><small>${esc(short(row.truth))}</small></li>`;

    // A few images at one place: at a question by their answer, at a prediction the right and the wrong ones.
    function some(id, leaf) {
      const read = few();
      if (read === 'loading') return '<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">Loading the images…</p></div>';
      if (read === 'failed') return failed;
      const sides = read.nodes[id] || {}, order = sidesOf(sides), several = read.judges > 1, total = order.reduce((n, side) => n + sides[side].n, 0);
      const thing = several ? 'answer' : 'image';
      const names = { unknown: 'No answer', right: 'Right', wrong: 'Wrong' }, many = order.length > 3;
      const groups = order.map((side) => {
        const { n, wrong, rows: at } = sides[side];
        const numbers = many ? `${count(n)}</small><small>${wrong ? `${count(wrong)} wrong` : 'all right'}`
          : `${count(n)}${leaf ? '' : wrong ? `, ${count(wrong)} wrong in the end` : ', all right in the end'}`;
        const group = `<h6>${esc(names[side] || answer(side))}<small>${numbers}</small></h6><ul>${at.map((one) => tile(read.rows[one], id, several)).join('')}</ul>`;
        return many ? `<div class="tv-side">${group}</div>` : group;
      }).join('');
      return `<div class="tv-block tv-images"><h5>Validation images</h5>${groups}
        <p class="tv-fine">${total ? `${total === read.answers ? `All ${plural(total, thing)}` : `${count(total)} of ${plural(read.answers, thing)}`} ${leaf ? 'end here' : id === 'r' ? 'start here' : 'come through here'}${several ? `, from ${count(read.judges)} judges` : ''}. Under each image is its right label. A red edge means that the tree gets it wrong.` : `None of the ${plural(read.answers, thing)} ${leaf ? 'end here' : 'come through here'}.`}</p>
        ${total > listed(id).length ? `<button type="button" class="tv-quiet" data-tv-images="ask">Show all ${count(total)}</button>` : ''}</div>`;
    }
    const failed = `<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">The images could not be loaded.</p>
          <button type="button" class="tv-quiet" data-tv-images="retry">Try again</button></div>`;

    // The images behind a question that the run learned: the training images that its writer had seen, and
    // where the check counted them, the validation images whose answer turned with it.
    function behind(id) {
      const all = run && get(run.behind, '', '', (reply) => reply.learned), one = all?.[id];
      if (!one) return '';
      const row = (images, tone, words) => `<ul>${images.filter((image) => image.src).map((image) => `<li><button type="button" data-tv-behind="${esc(image.id)}" data-src="${esc(image.src)}" data-truth="${esc(image.truth ?? '')}" data-words="${esc(words)}"${tone ? ` class="is-${tone}"` : ''} aria-label="${esc(`${image.id}. ${words}`)}">${picture(image)}</button>${image.truth ? `<small>${esc(short(image.truth))}</small>` : ''}</li>`).join('')}</ul>`;
      const turned = (way, tone, words) => (one[way]?.n ? `<h6>${words}<small>${count(one[way].n)}${one[way].images.length < one[way].n ? `, ${count(one[way].images.length)} shown` : ''}</small></h6>${row(one[way].images, tone, `${words} when this question came in.`)}` : '');
      const now = one.says?.length ? ` Before it, every image that came here was called ${label(one.was)}. Now it can also be called ${one.says.map(label).join(' or ')}.` : '';
      const elsewhere = one.written ? ` It was written in iteration ${count(one.written.k)} for another place in the tree${one.written.label ? `, where images were called ${label(one.written.label)}` : ''}, and then tried here.` : '';
      const right = turned('right', 'good', 'Turned right'), wrong = turned('wrong', 'wrong', 'Turned wrong');
      return `<div class="tv-block tv-images"><h5>Where this question came from</h5><p class="tv-fine">The run learned it in iteration ${count(one.k)}.${esc(elsewhere)}${esc(now)}</p>
        ${one.from.length ? `<h6>Written from<small>${plural(one.from.length, 'training image')}, with the right labels</small></h6>${row(one.from, '', 'A training image that the writer of this question saw, with its right label.')}` : '<p class="tv-fine">The record does not name the images that its writer saw.</p>'}
        ${right || wrong ? `<p class="tv-fine">Then the check read validation images with and without it${one.readings > 1 ? `, ${count(one.readings)} times` : ''}.</p>${right}${wrong}` : ''}</div>`;
    }

    // The images that pass one question or end at one prediction, wrong ones first.
    function block(id, leaf) {
      if (host.playing() || !run) return '';
      const origin = leaf ? '' : behind(id);
      if (!traced()) return `${run.traced.length ? '<div class="tv-block tv-images"><p class="tv-fine">The run kept no answers of single images for this step.</p></div>' : ''}${origin}`;
      return `${asked ? every(id, leaf) : some(id, leaf)}${origin}`;
    }
    function every(id, leaf) {
      const all = rows();
      if (all === 'loading') return '<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">Loading the images…</p></div>';
      if (all === 'failed') return failed;
      const here = all.filter((row) => passes(row, id));
      const wrong = here.filter(isWrong).length;
      const several = new Set(all.map((row) => row.judge)).size > 1;
      const thing = several ? 'answer' : 'image';
      const where = leaf ? 'end here' : id === 'r' ? 'start here' : 'come through here';
      const text = here.length
        ? `${here.length === all.length ? `All ${plural(all.length, thing)}` : `${count(here.length)} of ${plural(all.length, thing)}`} ${where}. ${
          wrong ? `<b>${count(wrong)}</b> ${wrong === 1 ? 'gets' : 'get'} a wrong label${leaf ? '' : ' in the end'}, shown first.` : 'All of them get the right label.'}`
        : `None of the ${plural(all.length, thing)} ${leaf ? 'end here' : 'come through here'}.`;
      return `<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">${text}</p>
        ${here.length ? `<ul>${here.slice(0, shown).map((row) => tile(row, id, several)).join('')}</ul>` : ''}
        ${here.length > shown ? `<button type="button" class="tv-quiet" data-tv-images="more">Show ${count(Math.min(MORE, here.length - shown))} more</button>` : ''}</div>`;
    }

    // One image: its picture, its label, and every answer that led to the tree's decision.
    function card() {
      const row = openRow();
      if (!row) return '';
      const list = around();
      const at = list.indexOf(row);
      const steps = row.path.map((step) => {
        const words = step.answer === 'unknown' ? 'No answer' : answer(step.answer);
        return `<li><button type="button" class="tv-step" data-tv-node="${esc(step.node)}"><b>Q${number(step.node) || ''}</b><span>${esc(host.question(step.node))}</span></button>
          <span class="tv-answer is-${esc(step.answer)}">${esc(words)}${Number.isFinite(step.p) ? `<small>${Math.round(step.p * 100)}%</small>` : ''}</span>
          ${step.reason ? `<q>${esc(step.reason)}</q>` : ''}</li>`;
      }).join('');
      return `<div class="tv-panel-top"><span class="tv-kicker kind-walk">Validation image ${esc(row.id)}</span>
          <button type="button" class="tv-clear" data-tv-images="close">${host.icons.close}<span>Close</span></button></div>
        <div class="tv-image-head">${picture(row)}<div><span class="ui-chip ui-chip--${isWrong(row) ? 'risk' : 'good'}">${isWrong(row) ? 'Wrong' : 'Right'}</span>
          <dl><div><dt>The tree says</dt><dd>${esc(said(row))}</dd></div><div><dt>Its label</dt><dd>${esc(label(row.truth))}</dd></div>
          <div><dt>Judge</dt><dd>${esc(host.judge(row.judge))}</dd></div></dl></div></div>
        ${steps ? `<div class="tv-block"><h5>What the judge answered</h5><ol class="tv-path tv-image-path">${steps}</ol>
          ${row.path.some((step) => Number.isFinite(step.p)) ? '<p class="tv-fine">The percentage is the judge’s own probability for its answer.</p>' : ''}</div>` : ''}
        <div class="tv-trace-controls">
          <button type="button" class="tv-quiet" data-tv-images="step" data-by="-1"${at > 0 ? '' : ' disabled'}>${host.icons.prev}<span>Previous</span></button>
          <button type="button" class="tv-quiet" data-tv-images="step" data-by="1"${at < list.length - 1 ? '' : ' disabled'}><span>Next</span>${host.icons.next}</button>
          <span class="tv-fine">${count(at + 1)} of ${count(list.length)}</span></div>`;
    }

    // A click in the card. Returns true when it was about the images.
    function click(button) {
      const { tvImage, tvImages: action } = button.dataset;
      if (button.dataset.tvBehind) {
        const { tvBehind, src, truth, words } = button.dataset;
        window.rushShowEvidence?.({ image_id: tvBehind, repo_rel_path: src, sme_truth: truth, run_id: run.id, votes: [], note: words });
        return true;
      }
      if (tvImage) open = { key: tvImage, from: button.dataset.tvFrom };
      else if (action === 'ask') asked = true;
      else if (action === 'retry') (asked ? run.sets : run.few).delete(traced());
      else if (action === 'more') shown += MORE;
      else if (action === 'close') { host.closed(open.from); open = null; return true; }
      else if (action === 'step') {
        const list = around();
        open.key = keyOf(list[list.indexOf(openRow()) + Number(button.dataset.by)]);
      } else return false;
      host.changed(tvImage ? '[data-tv-images="close"]' : action === 'step' ? `[data-by="${button.dataset.by}"]` : null);
      return true;
    }

    return {
      block, card, click,
      reset(id, versions) { run = id ? { id, traced: versions || [], sets: new Map(), few: new Map(), behind: new Map() } : null; asked = false; shown = FIRST; open = null; },
      // Another question or prediction was chosen, so the image steps aside.
      leave() { open = null; shown = FIRST; },
      // Where the open image ends in the tree on screen.
      leaf: () => openRow()?.leaf || null
    };
  };
})();
