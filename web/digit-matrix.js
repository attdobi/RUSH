// MNIST validation only. The experiment calls this split "test" internally.
// Only a baseline evaluation or a scored proposal can supply a matrix.
// Gate rechecks and final benchmark evaluations are separate measurements.
const RushDigitMatrix = (() => {
  const digits = Array.from({ length: 10 }, (_, i) => i);
  const summaryId = c => c.k === 0 ? c.test_run_id : c.candidate_run_id;
  const isDigit = s => /^[0-9]$/.test(s);

  function counts(summary, cycle, who, expected) {
    if (!summary || !summaryId(cycle) || summary.run_id !== summaryId(cycle)) return null;
    const id = who === 'system' ? 'majority_vote' : who;
    if (!Array.isArray(summary.labelers)) return null;
    const reader = summary.labelers.find(l => l?.labeler_id === id);
    const cm = reader?.metrics?.confusion_matrix;
    if (!cm || !Object.keys(cm).length || !Object.keys(cm).every(isDigit)) return null;
    const cells = digits.map(() => digits.map(() => 0));
    const mistakes = [];
    let correct = 0, wrong = 0;
    for (const [actual, row] of Object.entries(cm)) {
      if (!row || typeof row !== 'object') return null;
      for (const [pred, n] of Object.entries(row)) {
        if (!isDigit(pred) || !Number.isSafeInteger(n) || n < 0) return null;
        cells[actual][pred] = n;
        if (actual === pred) correct += n;
        else if (n) {
          wrong += n;
          mistakes.push({ actual, pred, n });
        }
      }
    }
    const decided = correct + wrong;
    const scores = cycle.k === 0 ? cycle.metrics?.test : cycle.metrics?.test_candidate;
    // Detect incomplete exports. Unanswered images have no predicted digit.
    for (const recorded of [reader.metrics.n, scores?.[who]?.n_decided ?? scores?.[who]?.n]) {
      if (recorded != null && decided !== recorded) return null;
    }
    if (expected != null && (!Number.isSafeInteger(expected) || expected < decided)) return null;
    mistakes.sort((a, b) => b.n - a.n);
    return { cells, correct, wrong, mistakes, undecided: expected == null ? null : expected - decided };
  }

  const stepName = k => k === 0 ? 'Start' : 'Iteration ' + k;

  function body(data, label, expected, esc) {
    const { cells, correct, wrong, undecided, mistakes } = data;
    const top = mistakes[0]?.n || 1;
    const rows = cells.map((row, t) => `<tr><th scope="row">${t}</th>${row.map((n, p) => {
      const cls = !n ? '' : t === p ? 'dm-hit' : n === top ? 'dm-hot' : 'dm-error';
      const title = `Actual ${t}, predicted ${p}. ${n} ${n === 1 ? 'image' : 'images'}.`;
      return `<td data-true="${t}" data-pred="${p}" data-count="${n}" class="${cls}" title="${title}">${n || '<span class="hx-sr">0</span>'}</td>`;
    }).join('')}</tr>`).join('');
    const list = mistakes.slice(0, 5).map(({ actual, pred, n }) =>
      `<li><span><b>${actual}</b> read as <b>${pred}</b></span><strong>${n} ${n === 1 ? 'image' : 'images'}</strong></li>`).join('');
    return `<div class="dm-totals">
        <div><strong data-dm-correct>${correct}</strong>Correct</div>
        <div><strong data-dm-wrong>${wrong}</strong>Wrong</div>
        <div><strong data-dm-undecided>${undecided ?? '—'}</strong>Undecided</div>
      </div>
      <div class="dm-content">
        <div class="dm-chart">
          <p class="dm-axes">Actual ↓ &nbsp; Predicted →</p>
          <table class="dm-grid" aria-label="${esc(label)}. Actual digits in rows, predictions in columns. Counts of images.">
            <thead><tr><th scope="col"><span class="hx-sr">Actual</span></th>${digits.map(d => `<th scope="col">${d}</th>`).join('')}</tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        <div class="dm-side">
          <p>Green shows correct digits. Red shows mistakes. Blank cells mean zero.</p>
          ${list ? `<h5>${mistakes.length > 5 ? 'Five most frequent mistakes' : 'Digits read incorrectly'}</h5><ul>${list}</ul>` : '<p>No wrong digits in this reading.</p>'}
          <p>${expected == null ? 'The validation total was unavailable.' : `${expected} validation images.`} The grid only includes images with a predicted digit.</p>
          <p>These are the first answers. The gate can recheck answers or compare a different set of images.</p>
        </div>
      </div>`;
  }

  async function render(host, a, exp, cycles, selected, who) {
    if (!host || exp.area !== 'MNIST_Digits') return;
    const cycle = cycles.find(c => c.k === selected);
    if (!cycle) { host.replaceChildren(); delete host.dataset.key; return; }
    const runId = summaryId(cycle);
    const key = JSON.stringify([exp.experiment_id, selected, who, runId, cycle.status, cycles.length]);
    if (host.dataset.key === key) return;
    host.dataset.key = key;
    const reader = who === 'system' ? 'Panel' : a.modelName(who);
    const outcome = !selected ? 'Starting policy' : cycle.status === 'accepted' ? 'Kept edit' : runId ? 'Proposed edit, not kept' : 'No separate score';
    const label = `${reader} · ${stepName(selected)} · ${outcome}`;
    const options = cycles.filter(c => summaryId(c) || c.k === selected);
    const steps = options.filter(c => Number.isSafeInteger(c.k)).map(c => `<button type="button" class="audit-seg" data-story-step="${c.k}" aria-pressed="${c.k === selected}">${stepName(c.k)}</button>`).join('');
    host.innerHTML = `<h4>MNIST confusion matrix</h4>
      <p>Validation · First reading</p>
      <p class="dm-label">${a.esc(label)}</p>
      ${options.length > 1 ? `<div class="audit-segs" role="group" aria-label="Select an iteration for the matrix and chart">${steps}</div>` : ''}
      <div class="dm-result" aria-busy="true"><p>Loading validation counts…</p></div>`;
    const result = host.querySelector('.dm-result');
    const summary = runId ? await a.fetchRunWebSummary(runId) : null;
    // The user can change the run, iteration or judge while the summary loads.
    if (!result.isConnected || host.dataset.key !== key) return;
    const expected = exp.test_n ?? cycle.gate?.comparison?.n_expected;
    const data = counts(summary, cycle, who, expected);
    if (data) result.innerHTML = body(data, label, expected, a.esc);
    else result.innerHTML = runId
      ? '<p>Digit counts are unavailable for this reading. Choose another iteration or judge.</p>'
      : '<p>This iteration had no separate validation reading. Choose a scored iteration to see its matrix.</p>';
    result.setAttribute('aria-busy', 'false');
  }

  return { counts, render };
})();
if (typeof module !== 'undefined') module.exports = RushDigitMatrix;
