// Prompt lab, Tree part: what every step of the growth did to missed images and to false alarms.
//
// The plot is the one of a graph run's learning curve (audit.js, mountTrade), fed with the tree run
// that tree-view.js has loaded: a point for the start, one for each question that was kept and a
// hollow one for each question that validation turned down. The panel beside it names the question,
// where the tree asks it, the training images behind it and why it was kept or not.
//
// Nothing is sent anywhere.
(function () {
  'use strict';

  const state = { read: null, run: null, name: '', k: null, plot: null, width: 0 };
  const isNum = (value) => typeof value === 'number' && Number.isFinite(value);
  const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;
  const view = () => window.rushTreeView?.state;
  const box = () => document.getElementById('tvPath');
  const esc = (value) => window.rushRunAudit.esc(String(value ?? ''));
  const answer = (value) => ({ gen_ai: 'AI', not_gen_ai: 'real photo' }[value] || String(value ?? '').replace(/_/g, ' '));

  // A tree run in the shape of a graph run, one check for each iteration. A run that checked several
  // questions of one iteration by themselves has no single before and after for it, and so no plot.
  function asRun(experiment) {
    const cycles = [];
    for (const c of experiment.cycles || []) {
      if (!isNum(c?.k)) continue;
      const splits = (c.splits || []).filter((split) => split.chosen);
      const checks = c.gate ? [c] : splits.filter((split) => split.gate);
      if (checks.length > 1) return null;
      const [check] = checks;
      const made = c.k && (c.gate ? c.new_version : check?.status === 'accepted' && check.new_version);
      cycles.push({
        ...c, gate: check?.gate, gate_reask: check?.gate_reask, made: made || '',
        status: !c.k ? 'baseline' : made ? 'accepted' : check ? 'rejected' : splits.some((split) => split.status === 'stacked') || c.stack ? 'stacked' : 'skipped',
        stack_gated_at: c.stack?.gated_at, stack_outcome: c.stack?.outcome,
        learned: splits.map((split) => ({ kind: 'node', node_id: split.leaf_id, change: 'added', title: split.chosen.question }))
      });
    }
    const measured = cycles.some((c) => c.gate?.objective === 'recall_fpr' && isNum(c.gate.recall_before));
    return measured ? { ...experiment, cycles, pool: undefined } : null;
  }

  const kept = () => state.run.cycles.filter((c) => c.made);
  const versionAfter = (k) => kept().filter((c) => c.k <= k).at(-1)?.made || view().versions[0]?.name || '';
  const questions = (name) => {
    const { versions } = view();
    const now = versions.find((v) => v.name === name), first = versions[0];
    return now && first ? now.tree.different - first.tree.different : kept().findIndex((c) => c.made === name) + 1;
  };

  // What the plot asks a run for (window.rushRunAudit answers the same for a graph run).
  const source = () => ({
    ...window.rushRunAudit, panelLeftOut: null,
    run: () => state.run, selectedK: () => state.k, select,
    runScorers: () => ['system'], versionInForceAfter: versionAfter,
    policyName: (name) => (questions(name) ? plural(questions(name), 'question') : 'Start'),
    startName: () => {
      const { root, different } = view().versions[0].tree;
      return different > 1 ? `a tree with ${different} questions` : `“${root.question || root.label}”`;
    }
  });

  // The question of a step, where it is asked, and the training images it was written from.
  function tell(c, isKept) {
    const splits = (c.stack_gate?.cycles || [c.k]).flatMap((k) => state.run.cycles.find((x) => x.k === k)?.splits || []).filter((split) => split.chosen);
    const [split] = splits;
    if (!split) return { why: window.rushTreeTrail.nothing(c, c.splits?.[0]) };
    const head = isKept ? 'Kept question' : c.gate ? 'Question it tried' : 'Question that waits for validation';
    if (splits.length > 1) {
      return { cause: 'Validation judged these questions together, so the change belongs to all of them.',
        learned: `<h5>${isKept ? 'Kept together' : 'Tried together'}</h5><ul class="audit-story-rules">${splits.map((s) => `<li><i>+</i><span>${esc(s.chosen.question)}</span></li>`).join('')}</ul>` };
    }
    const { chosen, candidates = [], class_counts: seen = {} } = split;
    const all = Object.values(seen).reduce((sum, n) => sum + n, 0), wrong = all - (seen[split.leaf_label] || 0);
    const passed = candidates.filter((cand) => cand.valid).length;
    return {
      learned: `<h5>${head}</h5>
        <p class="audit-story-key-title"><i>+</i><b>${esc(chosen.question)}</b></p>
        <p>Asked ${esc(window.rushTreeTrail.place(split.leaf_id))}. Yes means ${esc(answer(chosen.yes_label))}, no means ${esc(answer(chosen.no_label))}.</p>`,
      cause: [all ? `Until then the tree answered ${answer(split.leaf_label)} at this place. ${wrong} of ${plural(all, 'training answer')} there ${wrong === 1 ? 'was' : 'were'} wrong.` : '',
        candidates.length ? `The drafter suggested ${plural(candidates.length, 'question')}, and ${passed} passed the checks on the training images.` : ''].filter(Boolean).join(' ')
    };
  }

  // A point picks its step here and, where the run saved that tree, in the drawing above.
  function select(k) {
    state.k = k;
    const { versions, index } = view();
    const c = state.run.cycles.find((x) => x.k === k);
    const at = !k ? 0 : versions.findIndex((v) => v.name === (c?.made || `k${k}`));
    if (at >= 0 && at !== index) window.rushTreeView.showVersion(at);
    else state.plot.draw();
  }

  // The row of a step in the list of every question it tried.
  function openRow(k) {
    const list = document.getElementById('tvArchive');
    if (!list) return;
    list.open = true;
    const row = list.querySelector(`[data-tt-row="${k}:check"]`) || list.querySelector(`[data-tt-row="${k}:0"]`);
    if (!row) return;
    if (row.getAttribute('aria-expanded') !== 'true') row.click();
    list.querySelector(`[data-tt-row="${row.dataset.ttRow}"]`)?.scrollIntoView({ block: 'start', behavior: 'auto' });
  }

  function render() {
    const host = box(), st = view();
    if (!host || !st) return;
    const experiment = !st.example && !st.forest && !st.study && st.detail?.experiment;
    if (experiment !== state.read) {
      state.read = experiment;
      state.run = experiment ? asRun(experiment) : null;
      state.name = '';
    }
    host.hidden = !state.run || !window.rushRunAudit || !window.rushAudit?.mountTrade;
    if (host.hidden) return;
    const root = host.querySelector('#treeSteps');
    const name = st.versions[st.index]?.name || '';
    const fresh = !state.name;
    if (name !== state.name) {
      // The drawing moved on: the plot marks the step that made the tree on show.
      state.name = name;
      const made = state.run.cycles.find((c) => c.k && [c.made, `k${c.k}`, `check${c.k}`].includes(name));
      state.k = made ? made.k : st.index ? kept().at(-1)?.k ?? 0 : 0;
    }
    if (!state.plot) {
      state.plot = window.rushAudit.mountTrade(root, { source, tell, thing: 'question', whole: 'tree', opens: 'its details', onPick: openRow });
      if ('ResizeObserver' in window) {
        new ResizeObserver(() => {
          const width = root.offsetWidth;
          if (width && width !== state.width && state.run) { state.width = width; state.plot.draw(); }
        }).observe(root);
      }
    }
    if (fresh) state.plot.render();
    else state.plot.draw();
  }

  window.addEventListener('rush-tree-rendered', render);
  window.addEventListener('rush-audit-ready', render);
})();
