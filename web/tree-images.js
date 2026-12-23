// The validation images of a tree run and their way through the tree. A run records every answer
// of an image on its path. GET /api/tree-experiments/<run>/images/<version> serves them, and
// nothing is loaded before somebody asks for the images. tree-view.js draws the tree and passes in
// what is on screen (`host`). This file knows the images, and which one is open.
(() => {
  'use strict';
  const FIRST = 8;
  const MORE = 32;
  const keyOf = (row) => `${row.id} ${row.judge}`;
  const isWrong = (row) => row.label !== row.truth;
  const passes = (row, id) => row.leaf === id || row.leaf.startsWith(`${id}.`);

  window.rushTreeImages = (host) => {
    const { esc, label, answer, number } = host;
    let run = null; // {id, traced, sets: version -> its rows, 'loading' or 'failed'}
    let asked = false; // somebody wants to see the images of this run
    let shown = FIRST;
    let open = null; // {key, from}: the image, and the question or prediction it was chosen at
    const count = (n) => n.toLocaleString('en-US');
    const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;

    // A kept version and the check that kept it are the same tree, so either record will do.
    function traced() {
      const version = host.version();
      return (version?.traces || [version?.name]).find((name) => run?.traced.includes(name)) || null;
    }

    async function load(name) {
      const { id, sets } = run;
      sets.set(name, 'loading');
      try {
        const reply = await window.rushApiGetJson(`/api/tree-experiments/${encodeURIComponent(id)}/images/${name}`);
        sets.set(name, reply.images.sort((a, b) => isWrong(b) - isWrong(a) || a.id.localeCompare(b.id)));
      } catch (error) {
        sets.set(name, 'failed');
      }
      if (run?.sets === sets && traced() === name) host.changed();
    }

    // The images of the tree on screen: their rows, 'loading', 'failed', or null without a record.
    function rows() {
      const name = traced();
      if (!name) return null;
      if (!run.sets.has(name)) load(name);
      return run.sets.get(name);
    }

    const openRow = () => {
      const all = open && rows();
      return Array.isArray(all) ? all.find((row) => keyOf(row) === open.key) || null : null;
    };

    const picture = (row, extra = '') => `<img src="/api/thumbnail?path=${encodeURIComponent(row.src)}" alt="" loading="lazy" decoding="async"${extra}>`;
    const said = (row) => (row.label === null ? 'No answer' : label(row.label));

    // The images that pass one question or end at one prediction, wrong ones first.
    function block(id, leaf) {
      if (!traced() || host.playing()) return '';
      if (!asked) return '<div class="tv-block"><button type="button" class="tv-quiet" data-tv-images="ask">Show the validation images here</button></div>';
      const all = rows();
      if (all === 'loading') return '<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">Loading the images…</p></div>';
      if (all === 'failed') {
        return `<div class="tv-block tv-images"><h5>Validation images</h5><p class="tv-fine">The images could not be loaded.</p>
          <button type="button" class="tv-quiet" data-tv-images="retry">Try again</button></div>`;
      }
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
        ${here.length ? `<ul>${here.slice(0, shown).map((row) => `<li><button type="button" data-tv-image="${esc(keyOf(row))}" data-tv-from="${esc(id)}"${isWrong(row) ? ' class="is-wrong"' : ''}
          aria-label="${esc(`${row.id}. Its label is ${label(row.truth)}. The tree says ${said(row)}.${several ? ` Judge ${host.judge(row.judge)}.` : ''}`)}" title="${esc(`Label: ${label(row.truth)}. The tree says: ${said(row)}`)}">${picture(row)}</button></li>`).join('')}</ul>` : ''}
        ${here.length > shown ? `<button type="button" class="tv-quiet" data-tv-images="more">Show ${count(Math.min(MORE, here.length - shown))} more</button>` : ''}</div>`;
    }

    // One image: its picture, its label, and every answer that led to the tree's decision.
    function card() {
      const row = openRow();
      if (!row) return '';
      const list = rows().filter((other) => passes(other, open.from));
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
      if (tvImage) open = { key: tvImage, from: button.dataset.tvFrom };
      else if (action === 'ask') asked = true;
      else if (action === 'retry') run.sets.delete(traced());
      else if (action === 'more') shown += MORE;
      else if (action === 'close') { host.closed(open.from); open = null; return true; }
      else if (action === 'step') {
        const list = rows().filter((row) => passes(row, open.from));
        open.key = keyOf(list[list.indexOf(openRow()) + Number(button.dataset.by)]);
      } else return false;
      host.changed(tvImage ? '[data-tv-images="close"]' : action === 'step' ? `[data-by="${button.dataset.by}"]` : null);
      return true;
    }

    return {
      block, card, click,
      reset(id, versions) { run = id ? { id, traced: versions || [], sets: new Map() } : null; asked = false; shown = FIRST; open = null; },
      // Another question or prediction was chosen, so the image steps aside.
      leave() { open = null; shown = FIRST; },
      // Where the open image ends in the tree on screen.
      leaf: () => openRow()?.leaf || null
    };
  };
})();
