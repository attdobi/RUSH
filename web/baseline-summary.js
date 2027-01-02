// Overview: how good a model is out of the box. One card for each dataset, with the best of all models and the best on
// our own cards, each name leading to its run in the Run history. The counts come from baseline-runs.json, the file
// behind that history. Every model side by side stands on a page of its own, zero-shot.html.
(() => {
  'use strict';
  const SETS = [['mnist', 'MNIST', 'MNIST_Digits'], ['genai', 'GenAI', 'Generative_AI']];
  const host = document.querySelector('[data-zero-shot]'), section = host?.closest('section');
  if (!section) return;
  const { esc, count, ends, beside, caution } = window.rushStudyFormat;
  const share = (part, all) => `${(100 * part / all).toFixed(1)}%`;

  // Digits: the misses by true digit. The more misses, the stronger the colour.
  const missed = (run) => run.by_class.map((right) => run.images / 10 - right);
  const digit = (n) => (n ? `<td class="zero-cell" style="--tint:${Math.min(60, 12 + 4 * n)}%"><i>${n}</i></td>` : '<td class="zero-cell is-none"><i><span aria-hidden="true">·</span><span class="ui-sr">0</span></i></td>');
  const digits = (run) => `${missed(run).map(digit).join('')}<td class="zero-sum"><b>${run.images - run.right}</b><span>${share(run.right, run.images)}</span></td>`;
  // Pictures: a blue bar for the AI pictures found and an orange one for the real photos flagged.
  const bar = (part, all, kind) => `<td class="zero-rate is-${kind}"><span><b>${count(part)}</b> · ${share(part, all)}</span><i aria-hidden="true"><b style="width:${share(part, all)}"></b></i></td>`;
  const pictures = (run) => bar(run.found, run.ai, 'found') + bar(run.flagged, run.real, 'flagged');

  function cardHtml(data, [set, name, area]) {
    const photos = set === 'genai', { runs: all, images, caution: warned } = data.areas[area], runs = all.filter((run) => !run.beside), free = runs.filter((run) => data.models[run.model].where === 'cards');
    // Two models with the same count share their place.
    const level = (run) => (photos ? `${run.found} ${run.flagged}` : run.right), tied = (list) => list.filter((run) => level(run) === level(list[0]));
    const first = tied(runs), own = tied(free).filter((run) => !first.includes(run)), named = (list, alone, shared) => list.map((run) => row(run, list.length > 1 ? shared : alone)).join('');
    const row = (run, what) => `<tr><th scope="row"><a href="?demo=${set}#baseline-${esc(run.model)}">${esc(data.models[run.model].short || data.models[run.model].name)}</a><small>${what}</small></th>${photos ? pictures(run) : digits(run)}</tr>`;
    const [low, high] = ends(runs.map((run) => (photos ? run.found : run.images - run.right)));
    const head = photos ? ['AI found <span aria-hidden="true">↑</span><span class="ui-sr">, more is better</span>', 'Real flagged <span aria-hidden="true">↓</span><span class="ui-sr">, fewer is better</span>'] : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 'Misses'];
    return `<article class="zero-card"><h3>${name}</h3><p>${photos ? `${count(images.ai)} AI-made pictures and ${count(images.real)} real photos` : `${count(images.count)} handwritten digits, ${count(images.count / 10)} of each. Misses by true digit`}</p>
      <table class="zero-table is-${photos ? 'pictures' : 'digits'}"><thead><tr><th scope="col">Model</th>${head.map((one) => `<th scope="col">${one}</th>`).join('')}</tr></thead>
        <tbody>${named(first, warned ? 'best on these photos' : `best of ${runs.length}`, 'tied for best')}${named(own, 'best free one', 'tied for best free')}</tbody></table>
      <p>${photos ? `The ${runs.length} models find between ${low} and ${high} of the ${count(images.ai)} AI pictures.` : `The ${runs.length} models miss between ${low} and ${high} of the ${count(images.count)} digits.`}</p>${warned ? caution(warned) : ''}
      <a class="ui-btn" href="zero-shot.html?demo=${set}">All ${runs.length} models side by side <span aria-hidden="true">→</span></a></article>`;
  }

  beside('baseline-runs.json', document.currentScript.src).then((data) => {
    if (!data?.areas) return;
    host.innerHTML = `${SETS.map((set) => cardHtml(data, set)).join('')}<p class="zero-more">Every run with its prompt, settings and cost stands in the Run history: ${SETS.map(([set, name]) => `<a href="?demo=${set}#baselineRuns">${name}</a>`).join(', ')}</p>`;
    section.hidden = false;
    for (const link of document.querySelectorAll('[data-zero-jump]')) link.hidden = false;
  });
})();
