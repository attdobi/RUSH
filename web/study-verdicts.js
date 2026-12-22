// What a study's growth steps kept and which policy won its final reading. Reads two parts of a
// study's step: `growth` {steps, kept, before, after} with validation scores per reader, and `final`
// {primary_reader, verdicts, against_tuned_cutoff, cutoff}. The rule is in docs/graph-vs-tree-rule.md.
(() => {
  'use strict';
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const WORDS = { better: 'Better', worse: 'Worse', 'no answer': 'No clear answer', 'did not grow': 'Did not grow' };
  const count = (n) => Number(n).toLocaleString('en-US');
  const plural = (n, word) => `${count(n)} ${word}${n === 1 ? '' : 's'}`;
  const pct = (n) => (Number.isFinite(n) ? `${Number((n * 100).toFixed(1))}%` : '—');
  const points = (n) => {
    const value = Number((n * 100).toFixed(1));
    return `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value)}`;
  };
  const chance = (p) => (p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(3)}`);

  // "graph against simple question" → "Graph against the simple question"
  function question(name) {
    const [arm, other] = name.split(' against ');
    return `${arm.charAt(0).toUpperCase()}${arm.slice(1)} against the ${other}`;
  }
  const change = (name, rate) => `${name} ${points(rate.change)} points (95% interval ${points(rate.low)} to ${points(rate.high)})`;

  function verdict([name, v]) {
    const read = Number.isInteger(v.right_before);
    return `<li data-verdict="${esc(v.verdict.replace(/ /g, '-'))}"><b>${esc(question(name))}</b><strong>${esc(WORDS[v.verdict] || v.verdict)}</strong>
      ${read ? `<p>${count(v.right_before)} → ${count(v.right_after)} of ${count(v.n)} right. ${count(v.fixed)} fixed, ${count(v.broken)} newly wrong.</p>` : ''}
      <small>${esc(v.why.charAt(0).toUpperCase() + v.why.slice(1))}.${read
        ? ` ${change('Recall', v.recall)}, ${change('FPR', v.fpr)}, ${chance(v.p_adjusted)}.` : ''}</small></li>`;
  }

  function final(step, readerName) {
    const { verdicts, against_tuned_cutoff: tuned, cutoff, primary_reader: reader } = step.final || {};
    if (!verdicts || !Object.keys(verdicts).length) return '';
    const n = Object.values(verdicts).find((v) => v.n)?.n;
    // A policy can look better by flagging more. A tuned cutoff shows how far that alone gets.
    const control = cutoff && tuned && Object.entries(tuned).map(([arm, c]) => `the ${esc(arm)} ${count(c.right_after)}`).join(', ');
    return `<div class="study-verdicts"><p>${n ? `${esc(readerName(reader))} read ${count(n)} final images that no earlier step had used.` : ''}</p>
      <ul>${Object.entries(verdicts).map(verdict).join('')}</ul>
      ${control ? `<p>Moving the cutoff of the simple question to ${esc(cutoff.cutoff)} gets ${count(Object.values(tuned)[0].right_before)} right, ${control}.</p>` : ''}</div>`;
  }

  function growth(step, readerName) {
    const { steps, kept, before, after } = step.growth || {};
    if (!steps) return '';
    const word = step.kind === 'tree' ? 'question' : 'rule';
    const rows = Object.entries(before || {}).map(([reader, a]) => {
      const b = after?.[reader] || a;
      return `<li>${esc(readerName(reader))}: ${kept
        ? `${count(a.right)} → ${count(b.right)} of ${count(a.n)} validation images right, recall ${pct(a.recall)} → ${pct(b.recall)}, FPR ${pct(a.fpr)} → ${pct(b.fpr)}`
        : `${count(a.right)} of ${count(a.n)} validation images right, recall ${pct(a.recall)}, FPR ${pct(a.fpr)}`}</li>`;
    }).join('');
    return `<div class="study-growth"><p>${kept ? `Kept ${plural(kept, word)} in ${plural(steps, 'step')}.` : `Kept no ${word} in ${plural(steps, 'step')}.`}</p>
      ${rows ? `<ul>${rows}</ul>` : ''}</div>`;
  }

  window.rushStudyVerdicts = { final, growth };
})();
