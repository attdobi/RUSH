// What a study found: its result tables, what its growth steps kept and which policy won its final
// reading. Reads the study's `results` rows and two parts of a step: `growth` {steps, kept, before,
// after} with validation scores per reader, and `final` {primary_reader, policies, verdicts,
// comparisons, same_question_twice, against_tuned_cutoff, cutoff}, all about the primary reader.
// The rule for a verdict is in docs/graph-vs-tree-rule.md.
// It weighs recall against FPR, so ten digits get comparisons without a verdict.
(() => {
  'use strict';
  const { esc, count, plural, pct, capital, area: areaName, readerName } = window.rushStudyFormat;
  // What each verdict is called, and its chip colour.
  const WORDS = {
    better: ['Better', 'good'], worse: ['Worse', 'risk'],
    'better, not proven': ['Better, not proven', 'cool'], 'worse, not proven': ['Worse, not proven', 'warm'],
    'no answer': ['No clear answer'], 'did not grow': ['Did not grow']
  };
  const points = (n) => {
    const value = Number((n * 100).toFixed(1));
    return `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value)}`;
  };
  const chance = (p) => (p < 0.001 ? 'p &lt; 0.001' : `p = ${p.toFixed(3)}`);
  const compared = (step) => Object.entries(step.final?.verdicts || step.final?.comparisons || {});
  // The simple question should not differ from itself. If it does, whole readings drift.
  const drifts = (step) => step.final?.same_question_twice?.p <= 0.05;

  // The learned policies that beat the simple question. Without a verdict, more digits must be right
  // than chance explains, with the usual 5% shared by all the policies that were tried.
  function winners(step) {
    if (drifts(step)) return [];
    const tried = compared(step).filter(([name]) => name.endsWith(' against simple question'));
    return tried.filter(([, v]) => (v.verdict ? v.verdict === 'better' : v.right_after > v.right_before && v.p < 0.05 / tried.length))
      .map(([name]) => name.split(' against ')[0]);
  }

  // The learned policies with a gain inside the tolerance that the strict test did not prove.
  const gains = (step) => (drifts(step) ? [] : compared(step)
    .filter(([name, v]) => name.endsWith(' against simple question') && v.verdict === 'better, not proven').map(([name]) => name.split(' against ')[0]));

  // "graph against simple question" → "Graph against the simple question"
  function question(name) {
    const [arm, other] = name.split(' against ');
    return `${capital(arm)} against the ${other}`;
  }
  const change = (name, rate) => `${name} ${points(rate.change)} points (95% interval ${points(rate.low)} to ${points(rate.high)})`;

  function verdict([name, v]) {
    const read = Number.isInteger(v.right_before);
    const often = v.readings > 1;
    const [word, tone] = WORDS[v.verdict] || [];
    const p = v.p_adjusted ?? v.p;
    const numbers = [v.recall && change('Recall', v.recall), v.fpr && change('FPR', v.fpr), Number.isFinite(p) && chance(p)].filter(Boolean).join(', ');
    const facts = [v.why && esc(capital(v.why)), numbers].filter(Boolean);
    return `<li><b>${esc(question(name))}</b>${word ? `<span class="ui-chip${tone ? ` ui-chip--${tone}` : ''}">${word}</span>` : ''}
      ${read ? `<p>${count(v.right_before)} → ${count(v.right_after)} of ${count(v.n)} right${often ? ' in an average reading' : ''}. ${
        often ? `${plural(v.fixed, 'image')} right more often, ${count(v.broken)} less often.` : `${count(v.fixed)} fixed, ${count(v.broken)} newly wrong.`}</p>` : ''}
      ${facts.length ? `<small>${facts.join('. ')}.</small>` : ''}</li>`;
  }

  // Three checks on the verdicts. The true rule, which only the hidden-rule test has, shows the best
  // this reader can do. A tuned cutoff shows how far flagging more gets on its own.
  function controls(step) {
    const { comparisons, same_question_twice: twice, against_tuned_cutoff: tuned, cutoff } = step.final;
    const told = Object.entries(comparisons || {}).find(([name]) => name.startsWith('the true rule'))?.[1];
    const moved = cutoff && Object.values(tuned || {})[0];
    const checks = [
      told && `Told the true rule: ${count(told.right_after)} right.`,
      moved && `The simple question with its cutoff moved to ${Number(cutoff.cutoff.toFixed(3))}: ${count(moved.right_before)} right.`,
      twice && `The simple question against itself: ${count(twice.right_before)} → ${count(twice.right_after)} right, ${chance(twice.p)}. ${
        drifts(step) ? 'Whole readings drift, so none of these results is safe.' : 'No sign that whole readings drift.'}`
    ].filter(Boolean);
    return checks.length ? `<h4>Checks</h4><ul class="study-checks">${checks.map((text) => `<li>${text}</li>`).join('')}</ul>` : '';
  }

  function final(step) {
    if (!step.final) return '';
    const found = compared(step);
    const { n, readings } = found.map(([, v]) => v).find((v) => v.n) || {};
    const intro = found.length
      ? n && `${esc(readerName(step.final.primary_reader))} read ${count(n)} final images that no earlier step had used${readings > 1 ? `, ${count(readings)} times with each policy` : ''}.`
      : 'No run kept a rule, so the final images were read with the simple question alone.';
    return `<div class="study-verdicts">${intro ? `<p>${intro}</p>` : ''}
      ${found.length ? `<ul>${found.map(verdict).join('')}</ul>` : ''}${controls(step)}</div>`;
  }

  function growth(step) {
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

  // One table per dataset and image set, `here` first. The final images, read once, come before the rest.
  function tables(results, here) {
    const sets = [...new Set(results.map((r) => `${r.area}|${r.images || 'validation'}`))].map((key) => key.split('|'))
      .sort(([a, x], [b, y]) => (b === here) - (a === here) || (y === 'final') - (x === 'final'));
    return sets.map(([area, images]) => {
      const found = results.filter((r) => r.area === area && (r.images || 'validation') === images);
      const policies = [...new Set(found.map((r) => r.policy))];
      const several = policies.length > 1;
      // With several policies each reader heads its own rows. The same question asked again sits
      // under its first answers.
      const name = (r) => esc(several ? capital(r.policy) : readerName(r.reader));
      const notes = (r) => [r.readings > 1 ? `average of ${count(r.readings)} readings` : Number.isInteger(r.changed) && `${plural(r.changed, 'answer')} changed`,
        r.unanswered && (r.reader === 'panel' ? plural(r.unanswered, 'tie') : `${count(r.unanswered)} not answered`)].filter(Boolean).join(', ');
      const row = (r) => `<tr${r.reading > 1 ? ' class="is-again"' : ''}><th scope="row">${r.reading > 1 ? `<span class="ui-sr">${name(r)}, </span>Asked again` : name(r)}${
        notes(r) ? `<small>${notes(r)}</small>` : ''}</th><td>${esc(r.right)}</td><td>${pct(r.recall)}</td><td>${pct(r.fpr)}</td></tr>`;
      const body = [...new Set(found.map((r) => r.reader))].map((reader) => `<tbody>${several ? `<tr class="is-reader"><th scope="rowgroup" colspan="4">${esc(readerName(reader))}</th></tr>` : ''}${
        found.filter((r) => r.reader === reader).sort((x, y) => policies.indexOf(x.policy) - policies.indexOf(y.policy) || x.reading - y.reading).map(row).join('')}</tbody>`).join('');
      return `<div class="study-table"><table><caption>${esc(areaName(area))} · ${count(found[0].n)} ${esc(images)} images</caption>
        <thead><tr><th scope="col">${several ? 'Reader and policy' : 'Reader'}</th><th scope="col">Right</th><th scope="col">Recall</th><th scope="col">FPR</th></tr></thead>
        ${body}</table>${found.some((r) => r.unanswered) ? '<p>A tie or a missing answer is never counted as right.</p>' : ''}</div>`;
    }).join('');
  }

  window.rushStudyVerdicts = { final, growth, tables, winners, gains };
})();
