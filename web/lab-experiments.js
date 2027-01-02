// Prompt lab opens on an experiment, named by what it tried to learn, on which data, when and how well
// it did. The one picker sets the graph, the tree, the traces and the judge's prompt together, so no
// part of the lab needs a run or a version number. Read from GET /api/studies (studies.js).
// Each dataset is an experiment of its own, so the lab lists only this one's. The archive (demos.js)
// keeps its own pickers.
(() => {
  'use strict';
  const host = document.getElementById('labExperiment');
  const empty = document.getElementById('labNothing');
  const lab = document.getElementById('policyEvolution');
  const runs = document.getElementById('experimentSelect');
  if (!host || !lab || (!window.rushLabExample && (window.rushArchive || !window.rushStudies))) return;
  const here = window.rushActiveDemo().policyGraph.area;
  const { esc, count, capital, readerName, simpleQuestion, soFar, learners, toBeat, refill, oneMethod, aside, METHOD, labelers } = window.rushStudyFormat;
  const SIMPLE = 'simple question';
  // How a learned graph or tree did in its final test: against similar labeled digits alone where the method has them
  // (one method for every model), else against the simple question.
  const verdictOn = (final, kind) => final?.against_level_0?.[kind] || final?.verdicts?.[`${kind} against ${SIMPLE}`];
  const noun = here === 'Generative_AI' ? 'images' : 'digits';
  const nounOf = (area) => (area === 'Generative_AI' ? 'images' : 'digits');
  const shortDay = (iso) => new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  // A graph step without iterations only reads the simple question.
  function grows(step) { return Boolean(step.growth || step.progress?.of || step.kind === 'tree'); }
  const runOf = (step) => step?.records?.find((r) => r.kind === step.kind)?.id || step?.run_id || null;
  if (window.rushLabExample) {
    example(window.rushLabExample);
    // The run on show, for the pickers of runs, policy-graph.js and tree-view.js. The archive has its own.
    if (!window.rushArchive) window.rushLabExperiment = Promise.resolve({ graph: window.rushLabExample.run, tree: window.rushLabExample.tree });
    return;
  }

  // Prompt lab opens on one graph and one tree of each dataset (demos.js). One line says what they are and
  // leads to the newest run: of a graph on the Graph tab and of a tree on the Tree tab, because a study can
  // grow only one of them.
  function example({ made, run, tree }) {
    const { esc, count, soFar: far, refill: write } = window.rushStudyFormat, area = window.rushActiveDemo().policyGraph.area;
    // The day as the visitor's clock had it, like every other date of the drawings.
    const day = (id) => { const [, y, mo, d, h, mi] = /(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)/.exec(id).map(Number); return new Date(Date.UTC(y, mo - 1, d, h, mi)).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }); };
    const from = (id, text, kind) => `<span data-made="${kind}"><b>${window.rushIsArchived(id) ? `Example from an earlier run, ${day(id)}` : `Grown on ${day(id)}`}:</b> ${esc(text)}</span>`;
    // Between the graph in front and the larger one before it.
    const before = window.rushEarlierExample, there = before && (run === before.run ? ['1', 'Back to the newest graph'] : ['earlier', `The graph of ${day(before.run)}: ${before.rules} rules`]);
    const larger = there ? ` <a data-made="graph" href="?${window.rushAreaQuery(area)}&amp;example=${there[0]}#lab">${esc(there[1])} <span aria-hidden="true">→</span></a>` : '';
    const step = (r, wanted) => r.steps.find((s) => s.area === area && s.kind === wanted), onShow = (r, kind) => runOf(step(r, kind)) === { graph: run, tree }[kind];
    // A graph or tree that won its final test says so here.
    const scoreOf = (r, kind) => { const won = verdictOn(step(r, 'final')?.final, kind); return won?.verdict === 'better' ? `: ${count(won.right_before)} → ${count(won.right_after)} of ${count(won.n)} right` : ''; };
    const newest = (records, kind) => {
      // One that learned nothing has no drawing, so the link passes over it.
      const all = (records || []).filter((r) => !aside(r) && step(r, kind) && r.steps.some((s) => s.area === area && grows(s))), record = all.find((r) => step(r, kind).growth?.kept || (r.status === 'running' && !step(r, kind).growth)) || all[0];
      if (!record) return '';
      const now = step(record, kind), state = now.status === 'running' && now.progress ? `, growing now: ${far(now)}` : record.status === 'running' ? ', running now' : '';
      // The run on show needs no other name than its result. Once a newer run has the link, that result stays in front of it.
      const own = onShow(record, kind), score = scoreOf(record, kind), mine = own ? '' : all.filter((r) => onShow(r, kind)).map((r) => scoreOf(r, kind))[0];
      const name = own && score ? 'Final test' : `Newest run${record === all[0] ? '' : ' that learned something'}${oneMethod(record) ? `, ${readerName(record.learner).replace(/ \(.*\)$/, '')}` : ''}`;
      return `${mine ? ` <span data-made="${kind}">Final test${mine}</span>` : ''} <a data-made="${kind}" href="?${window.rushAreaQuery(area)}&amp;now=1#${kind === 'tree' ? 'policy-tree' : 'lab'}">${name}${state || (mine ? '' : score)} <span aria-hidden="true">→</span></a>`;
    };
    // Once the visitor has chosen the tree of another run (Details), the line names that one and leads back.
    let records = null, other = '';
    function show() {
      write(host, `<p class="lab-example">${from(run, made.graph, 'graph')}${newest(records, 'graph')}${larger}${other
        ? `<span data-made="tree"><b>Another run:</b> ${esc(other)}</span> <a data-made="tree" data-example-back href="#policy-tree">Back to the example <span aria-hidden="true">→</span></a>`
        : from(tree, made.tree, 'tree') + newest(records, 'tree')}</p>`);
      host.hidden = false;
    }
    show();
    window.rushStudies?.then((data) => { records = data?.records; show(); });
    window.addEventListener('rush-studies-changed', ({ detail }) => { if (detail) { records = detail.records; show(); } });
    window.addEventListener('rush-tree-rendered', () => {
      const { id, name } = window.rushTreeView?.shown() || {}, now = !name || id === tree ? '' : name;
      if (now !== other) { other = now; show(); }
    });
    host.addEventListener('click', (event) => { if (event.target.closest?.('[data-example-back]')) window.rushTreeView.open(tree); });
  }

  // One experiment per dataset and hidden rule of a study, newest first. Reading the simple question
  // counts as one only when the study grew nothing from it.
  function experimentsOf(record) {
    const found = new Map();
    for (const step of record.steps) {
      const key = `${step.area}|${step.group || ''}`;
      if (!found.has(key)) found.set(key, { id: `${record.study_id}|${key}`, area: step.area, rule: step.group, record, steps: [] });
      found.get(key).steps.push(step);
    }
    return [...found.values()].reverse().map((one) => {
      const grown = one.steps.some(grows);
      const begun = (s) => s.status !== 'waiting' || record.status === 'running';
      const grew = (kind) => (grown ? one.steps.find((s) => s.kind === kind && begun(s)) : undefined);
      const tested = (window.rushStudyVerdicts?.joined(one.steps) || one.steps).find((s) => s.kind === 'final'), open = Boolean(tested?.final) && window.rushStudyVerdicts?.unfinished(tested);
      const final = open ? undefined : tested?.final;
      const scores = (record.results || []).filter((r) => r.area === one.area && r.policy === SIMPLE && r.reading === 1 && (r.images || 'validation') === 'validation');
      return { ...one, graph: grew('graph'), tree: grew('tree'), final, open, scores, simple: scores.find((r) => r.reader === 'panel'), at_once: record.per_request, side: aside(record), method: oneMethod(record), pictures: tested?.pictures };
    }).filter((one) => one.graph || one.tree || one.simple);
  }

  // A tree can start from the answers of a graph that an earlier study grew (the step's `policy`). That
  // graph is then shown with it, marked as `borrowed`.
  function lend(found) {
    for (const one of found) {
      const from = one.steps.find((s) => s.policy)?.policy, owner = from && found.find((other) => other !== one && runOf(other.graph) === from);
      if (owner && !one.graph) Object.assign(one, { graph: owner.graph, borrowed: true });
    }
    return found;
  }
  // The experiment that grew this run or shows this tree.
  const grownIn = (list, id) => (id ? list.find((one) => runOf(one.tree) === id || (!one.borrowed && runOf(one.graph) === id)) : undefined);

  // How far the graph or the tree got, and for which reader: on the fresh final images when they were
  // read, else on validation. A step that runs says what it has kept so far.
  function result(one, kind) {
    const step = one[kind], v = verdictOn(one.final, kind);
    if (!step) return null;
    if (step.status !== 'completed') return { state: { running: 'growing', waiting: 'waiting' }[step.status] || 'stopped', learned: step.progress?.learned };
    if (!step.growth?.kept) return { state: 'nothing' };
    // What grows on a second look keeps that look first. It has a graph or tree to draw, also when no text was kept.
    const bare = Boolean(step.growth.second_look) && step.growth.learned?.length === 0;
    if (Number.isInteger(v?.right_before)) return { state: 'grew', bare, before: v.right_before, after: v.right_after, n: v.n, reader: one.final.primary_reader, verdict: v.verdict, fresh: true };
    const reader = one.final?.primary_reader || Object.keys(step.growth.before || {})[0];
    const [a, b] = [step.growth.before?.[reader], step.growth.after?.[reader]];
    return a && b ? { state: 'grew', bare, before: step.growth.second_look ?? a.right, after: b.right, n: a.n, reader } : { state: 'grew', bare };
  }
  // A graph or tree worth showing: finished, or growing with something kept.
  const visible = (r) => r?.state === 'grew' || (r?.state === 'growing' && r.learned?.length > 0);
  const taught = (r) => visible(r) && !r.bare;
  // The lab opens on one of these, and on any other run only when there is none.
  const worthOpening = (one, kind) => ['grew', 'growing', 'waiting'].includes(result(one, kind)?.state);
  const learnerOf = (one) => one?.record.learner;
  // The one thing a study grows, if it grows only a graph or only a tree.
  const alone = (one) => (one.borrowed ? '' : one.tree && !one.steps.some((s) => s.kind === 'graph') ? 'tree' : one.graph && !one.steps.some((s) => s.kind === 'tree') ? 'graph' : '');
  const learnedOf = (one) => (one.borrowed ? 'graph and tree together' : alone(one) === 'tree' ? 'tree' : 'rules');
  // Two studies of one dataset differ in the model that learns, so its name tells them apart.
  function learnedBy(one) {
    const learner = learnerOf(one);
    return learner && (one.side || one.method || learners(given, one.area).length > 1) ? `${readerName(learner).replace(/ \(.*\)$/, '')}’s ${learnedOf(one)}` : '';
  }
  const title = (one) => (one.side ? 'Side test: ' : '') + (one.rule ? capital(one.rule.replace(/^Rule \d+: */, ''))
    : one.graph || one.tree ? learnedBy(one) || `Learned ${learnedOf(one)}` : 'The simple question alone');
  function score(one) {
    const [graph, tree] = [one.borrowed ? null : result(one, 'graph'), result(one, 'tree')];
    if ([graph, tree].some((r) => r?.state === 'growing')) return 'growing now';
    const best = [graph, tree].filter((r) => r?.n && !r.bare).sort((a, b) => b.after - a.after)[0];
    if (best) return `${count(best.before)} → ${count(best.after)} of ${count(best.n)} right${graph?.n && tree?.n && graph.after !== tree.after ? ` with the ${best === graph ? 'graph' : 'tree'}` : ''}`;
    if (one.graph || one.tree) return one.record.status === 'running' ? 'running now' : [graph, tree].some((r) => r?.state === 'stopped') ? 'stopped early' : one.borrowed ? 'the tree learned nothing' : 'nothing learned';
    // The learner's own score, as in the experiments that grew something.
    const { right, n } = toBeat(learners(given, one.area), one.scores)[0]?.row || one.simple;
    return `${count(right)} of ${count(n)} right`;
  }
  const label = (one) => `${title(one)} · ${shortDay(one.record.started_at)} · ${score(one)}`;

  function said(one, kind) {
    const r = result(one, kind), name = capital(kind);
    if (!r) return '';
    if (kind === 'graph' && one.borrowed && !r.fresh) return '<b>Graph:</b> grown by an earlier experiment. The tree starts from its answers.';
    if (r.state === 'growing') return `<b>${name}:</b> growing now${one[kind].progress ? `, ${soFar(one[kind])}` : ''}.`;
    if (r.state === 'waiting') return `<b>${name}:</b> waiting to start.`;
    if (r.state === 'stopped') return `<b>${name}:</b> stopped early.`;
    if (r.state === 'nothing') return `<b>${name}:</b> learned nothing.`;
    if (r.bare) return `<b>${name}:</b> kept no ${kind === 'tree' ? 'question' : 'rule'}, so it answers like similar labeled digits alone.`;
    const duel = r.fresh && window.rushStudyVerdicts.duel?.({ final: one.final }), beaten = duel && duel.ahead === kind && !one[duel.behind] ? ` It beat the ${duel.behind} of an earlier study, which got ${count(duel.other)}.` : '';
    return r.n ? `<b>${r.fresh && one.borrowed && kind === 'tree' ? 'Both together' : name}:</b> ${esc(readerName(r.reader))} went from ${count(r.before)} to ${count(r.after)} of ${count(r.n)} ${!r.fresh ? 'validation' : one.method ? 'final' : 'new'} ${nounOf(one.area)} right${r.verdict ? ` (${window.rushStudyVerdicts.word(r.verdict)})` : ''}.${beaten}` : '';
  }
  function sentence(one) {
    const { best_start: id, against_best_start: found } = one.final || {}, [v] = Object.values(found || {});
    return [one.method && `<b>${METHOD}:</b> what was learned counts only for what it adds to similar labeled digits alone.`, one.side && `<b>Side test, outside the agreed experiment:</b> ${esc(labelers([one.record]))} labels in place of the cheap models.`, said(one, 'graph'), said(one, 'tree'), one.final && window.rushStudyVerdicts.duel?.(one)?.unlike, v && `<b>Best without learning:</b> ${esc(readerName(id))} with ${count(v.right_before)}.`, one.open && 'Its final test is not finished.'].filter(Boolean).join(' ');
  }

  let all = [], given = {}, planned = [], ended = new Set(), shown = null, question = '', answered = false, loaded = false;
  const linkTo = (one) => {
    const graph = !one.borrowed && runOf(one.graph), tree = runOf(one.tree);
    return `?${window.rushAreaQuery(one.area)}${graph ? `&run=${encodeURIComponent(graph)}#lab` : tree ? `&tree=${encodeURIComponent(tree)}#policy-tree` : '&now=1#lab'}`;
  };
  const rulesOf = (one) => { const n = one.graph.growth?.learned?.length; return n ? `${count(n)} rule${n === 1 ? '' : 's'}` : 'rules'; };
  const learnedSomething = (one) => ['graph', 'tree'].some((kind) => taught(result(one, kind)));

  function render() {
    const mine = all.filter((one) => one.area === here);
    // Findings shows a study from its final reading on. Until then its steps can be followed.
    const [page, link] = shown && !shown.final && (shown.graph || shown.tree || shown.record.status === 'running') ? ['loop', 'Steps and cost'] : ['findings', 'Full result'];
    const markup = `${mine.length > 1 ? `<label><span class="ui-kicker">Experiment</span><select id="labExperimentSelect">${mine.map((one) =>
      `<option value="${esc(one.id)}"${one === shown ? ' selected' : ''}>${esc(label(one))}</option>`).join('')}</select></label>` : ''}
      <p>${!shown ? 'No experiment has run on this dataset yet.' : shown.graph || shown.tree ? `${shortDay(shown.record.started_at)}. ${sentence(shown)}`
        : `So far only the simple question was tested here, on ${shortDay(shown.record.started_at)}.`} <a href="#${page}">${link} <span aria-hidden="true">→</span></a></p>`;
    refill(host, markup);
    host.hidden = false;
    renderEmpty();
    // Without a graph no rule joins the question, so the Judge tab (lab.js) shows it alone.
    const only = !shown ? '' : shown.borrowed ? 'below' : alone(shown);
    if (only !== window.rushLabAlone) {
      window.rushLabAlone = only;
      window.dispatchEvent?.(new Event('rush-lab-experiment'));
    }
  }

  // A run that kept nothing yet is drawn all the same: its question, and every rule or question it
  // tried (growth-map.js). The record is read again when an iteration is done. Once the run has grown a
  // graph or tree, that comes first and the map of all its tries stays below it.
  const growth = document.createElement?.('div') || {};
  growth.className = 'lab-growth';
  growth.hidden = true;
  empty.before?.(growth);
  let read = '', drawn = null;
  async function renderGrowth(kind, wanted) {
    const step = shown?.[kind], id = runOf(step), map = window.rushGrowthMap, grown = Boolean(shown) && result(shown, kind)?.state === 'grew';
    growth.hidden = !(wanted && map && step);
    if (growth.hidden) return;
    const drawing = grown && lab.querySelector?.(kind === 'tree' ? '#policy-tree' : '.policy-graph-block');
    if (drawing && drawing.nextElementSibling !== growth) drawing.after(growth);
    else if (!drawing && empty.previousElementSibling !== growth) empty.before?.(growth);
    const key = [kind, id, step.status, step.progress?.done, step.progress?.tries].join();
    if (read === key) return;
    read = key;
    const state = { growing: 'running', waiting: 'waiting' }[result(shown, kind)?.state] || 'over', of = step.progress?.of || step.growth?.steps || 20;
    const draw = (steps, more) => map.mount(growth, { kind, question, steps, titled: grown, of, state, start: kind === 'tree' && shown.borrowed ? `The tree starts from the answers that the judges gave with the graph’s ${rulesOf(shown)}.` : '',
      done: state === 'running' ? step.progress?.done || 0 : steps.length, ...more });
    let run = null;
    if (id) {
      // A long record takes a moment. The question stands there meanwhile, unless this run's map does already.
      if (drawn !== id) draw([], { state: 'loading' });
      const answer = await window.rushApiGetJson(`/api/${kind === 'tree' ? 'tree-experiments' : 'experiments'}/${encodeURIComponent(id)}`).catch(() => null);
      run = answer?.experiment || answer;
    }
    if (read !== key) return;
    drawn = id;
    // What the tree asks now, or asked in the end.
    const asks = step.progress?.learned || (step.growth?.kept === 0 ? [] : step.growth?.learned);
    draw(kind === 'tree' ? map.treeSteps(run, asks) : map.graphSteps(run), { of: step.progress?.of || run?.k_max || of });
  }

  // What stands in place of a graph, a tree or its steps when there is none.
  function renderEmpty() {
    if (!loaded) return;
    const mode = lab.dataset.labMode;
    const kind = mode === 'tree' ? 'tree' : 'graph';
    const r = shown && result(shown, kind);
    const missing = ['graph', 'tree', 'history'].includes(mode) && !visible(r);
    // A run that learned nothing still has its steps, and a tree its start and the questions it tried.
    lab.toggleAttribute('data-lab-nothing', missing && !(shown?.[kind] && mode !== 'graph' && runOf(shown[kind])));
    empty.hidden = !missing;
    // While a run grows, its drafts stay in view above the graph or tree that it has so far, and below it afterwards.
    renderGrowth(kind, mode !== 'history' && (missing || (['graph', 'tree'].includes(mode) && ['growing', 'grew'].includes(r?.state))));
    // A tree that learned nothing has no diagram worth drawing, so its page opens on the questions it tried.
    const tried = mode === 'tree' && r?.state === 'nothing';
    lab.toggleAttribute('data-tree-nothing', tried);
    if (!missing) return;
    const mine = all.filter((one) => one.area === here && one !== shown);
    const has = (one, what) => taught(result(one, what)) && !(what === 'graph' && one.borrowed);
    const other = mine.find((one) => has(one, kind)) || mine.find(learnedSomething);
    const name = other && (other.rule ? title(other).replace(/^./, (c) => c.toLowerCase()) : learnedBy(other));
    const see = other ? `<a class="ui-btn ui-btn--primary" href="${esc(linkTo(other))}" data-lab-open="${esc(other.id)}">See a learned ${has(other, kind) ? kind : has(other, 'graph') ? 'graph' : 'tree'}${name ? `: ${esc(name)}` : `, ${shortDay(other.record.started_at)}`}</a>` : '';
    const only = shown && !shown[kind] && alone(shown);
    if (only) {
      empty.innerHTML = `<h3>This experiment ${shown.record.status === 'running' ? 'grows' : 'grew'} only a ${only}</h3>
        <p>${only === 'tree' ? 'The tree, every question it tried and what became of each are' : 'The graph and every rule it kept are'} on the ${capital(only)} tab.</p>
        <p class="lab-ways"><a class="ui-btn" href="#${only === 'tree' ? 'policy-tree' : 'lab-graph'}">See its ${only}</a>${see}</p>`;
      return;
    }
    const next = planned.find((s) => !ended.has(s.id) && s.steps.some((step) => step.area === here && step.kind === kind));
    const remark = shown?.[kind]?.remarks?.[kind];
    if (r?.state === 'stopped' && shown[kind].growth?.kept && mode === kind) {
      empty.innerHTML = `<h3>This ${kind} was stopped early</h3><p>${remark ? esc(remark) : 'Its run ended before it was done, so it has no result.'} What it had learned by then is below.</p>`;
      return;
    }
    // The first answer comes from the graph when the tree starts from one.
    const get = kind === 'tree' && shown?.borrowed ? `get this question and the graph’s ${rulesOf(shown)}` : 'get only this question', still = get.replace('get ', 'still get ');
    const words = !r ? [mode === 'history' ? 'No steps to trace yet' : `No ${kind} yet`, `The judges ${get}:`]
      : r.state === 'growing' ? [`This ${kind} is growing now`, `Every ${kind === 'tree' ? 'question' : 'rule'} it tries is drawn above. Until it keeps one, the judges ${get}:`]
      : r.state === 'waiting' ? [`This ${kind} has not started`, `An earlier step of the experiment is still running. Until then the judges ${get}:`]
      : r.state === 'stopped' ? [`This ${kind} was stopped early`, `${remark ? esc(remark) : 'Its run ended before it was done, so it has no result.'} The judges ${still}:`]
      : [`This ${kind} learned nothing`, `${remark ? esc(remark) : `None of the ${kind === 'tree' ? 'questions' : 'rules'} it tried passed the checks.`} So the judges ${still}:`];
    // The traces list what each iteration tried, so there the note only leads to them.
    if (r && mode === 'history' && runOf(shown?.graph) && (r.state !== 'growing' || shown.graph.progress?.done)) {
      const why = r.state === 'growing' ? 'It has kept no rule yet.' : r.state === 'stopped' ? 'Its run ended before it was done, so it has no result.' : 'It kept no rule.';
      empty.innerHTML = `<h3>${esc(words[0])}</h3><p>${remark ? esc(remark) : why} Below is what each iteration tried and why it was dropped.</p>`;
      return;
    }
    empty.innerHTML = `<h3>${esc(words[0])}</h3><p>${words[1]}</p>${question ? `<blockquote>${esc(question)}</blockquote>`
        : `<p class="hint">${answered ? 'The question could not be loaded. Reload the page to see it.' : 'Loading the question…'}</p>`}
      ${kind === 'tree' && shown?.borrowed ? '' : scoresHtml()}
      ${r || !shown ? '' : `<p>${next?.waits_for ? `Growing a ${kind} from this question is planned and waits for ${esc(next.waits_for)}.` : next ? `Growing a ${kind} from this question is planned.` : ''} It has to beat the model that learns, and is only worth it if it also beats the best model.</p>`}
      ${see && `<p>${see}</p>`}`;
  }

  // What each judge gets right with the question alone. The two numbers to beat come first.
  function scoresHtml() {
    // A growth run reads the same validation images with one judge, so the others' scores come from the
    // study that read them with all.
    const { simple, scores, at_once } = all.find((one) => one.area === here && one.simple) || {};
    if (!simple) return '';
    const own = learnerOf(shown), first = toBeat(own ? [own] : learners(given, here), scores), beat = first.map(({ row }) => row);
    const rest = scores.filter((r) => !beat.includes(r) && !r.reader.startsWith('decisions/')).sort((a, b) => (a === simple) - (b === simple) || b.right - a.right);
    const rows = [...first, ...rest.map((row) => ({ row, role: '' }))];
    // These come from another study when the one on show did not ask all judges.
    const other = shown && !shown.scores.includes(simple);
    // What the model that learns got in this run, before anything was learned.
    const start = other && ['graph', 'tree'].map((kind) => shown[kind]?.growth?.before?.[own]).find(Boolean), one = shown?.record.per_request === 1 ? ', one at a time' : '';
    const said = start ? `With this question alone, ${esc(readerName(own))} got <b>${count(start.right)}</b> of ${count(start.n)} validation ${noun} right in this run${one}. An earlier test asked every judge, on ${count(simple.n)} ${noun}${one && at_once > 1 ? ` and ${count(at_once)} at a time` : ''}:`
      : `With this question alone, on ${count(simple.n)} validation ${noun}:`;
    return `${other ? `<p class="hint">${said}</p>` : ''}<dl class="lab-scores" aria-label="Right answers with this question alone">${rows.map(({ row: r, role }) => `<div><dt>${esc(readerName(r.reader))}${role && `, ${role}`}</dt><dd>
      <i aria-hidden="true"><i style="width:${(100 * r.right / r.n).toFixed(1)}%"></i></i><b>${count(r.right)}</b> of ${count(r.n)}</dd></div>`).join('')}</dl>
      <p><a href="#summary">Every ${noun.slice(0, -1)} and answer <span aria-hidden="true">→</span></a></p>`;
  }

  // The visitor can pick a run that no experiment shows, such as a first try. The pages then stay on it.
  let strayed = false, awaited = null;
  async function follow(run) {
    awaited = null;
    if (await window.rushFollowRun?.(run) === false) awaited = run; // Not listed yet. The next answer of the server asks again.
  }

  // The studies as the server has them now. The experiment on screen keeps its place.
  function take(data) {
    const { id } = shown || {}, tree = () => shown && [runOf(shown.tree), shown.tree?.status, shown.tree?.progress?.learned?.length].join(), had = tree(), graph = runOf(shown?.graph);
    // The agreed experiment comes first, so the lab opens on it.
    all = lend((data?.records || []).flatMap(experimentsOf)).sort((a, b) => a.side - b.side);
    given = data || {};
    planned = given.studies || [];
    ended = new Set((data?.records || []).filter((r) => r.status === 'completed').map((r) => r.study));
    shown = all.find((one) => one.id === id) || null;
    // Graph and tree start later than the study, each as a run of its own, and start again when a stopped
    // study goes on. From then on the graph's run follows itself.
    const now = shown && runOf(shown.graph);
    if (now && !strayed && (now !== graph || now === awaited)) follow(now);
    if (shown && tree() !== had) window.rushTreeView?.open(runOf(shown.tree), true);
  }
  window.addEventListener('rush-studies-changed', ({ detail }) => {
    if (!loaded || !detail) return;
    take(detail);
    render();
  });

  // The graph, the traces and the judge's prompt follow the graph's run; the tree has a run of its own.
  function show(one) {
    shown = one;
    strayed = false;
    render();
    const run = runOf(one.graph) || runOf(one.steps.find((s) => s.kind === 'graph'));
    if (run && runs.value !== run && [...runs.options].some((o) => o.value === run)) {
      runs.value = run;
      runs.dispatchEvent(new Event('change', { bubbles: true }));
    }
    window.rushTreeView?.open(runOf(one.tree));
  }
  function pick(id) {
    const one = all.find((entry) => entry.id === id);
    if (!one || one === shown) return;
    if (one.area === here) show(one);
    else window.location.href = linkTo(one);
  }
  host.addEventListener('change', (event) => pick(event.target.value));
  empty.addEventListener('click', (event) => {
    const id = event.target.closest('[data-lab-open]')?.dataset.labOpen;
    if (!id || all.find((one) => one.id === id)?.area !== here) return;
    event.preventDefault();
    pick(id);
  });
  new MutationObserver(renderEmpty).observe(lab, { attributes: true, attributeFilter: ['data-lab-mode'] });
  let opened = null;
  window.addEventListener('rush-tree-rendered', () => {
    if (!shown || opened === shown || result(shown, 'tree')?.state !== 'nothing') return;
    opened = shown;
    document.getElementById('tvArchive').open = true;
  });
  // A run picked on the Run page moves the lab to its experiment. The first one named is the page's own
  // choice: the newest run there is, which is an older experiment's while a new one has yet to begin its graph.
  let heard;
  window.addEventListener('rush-run-changed', (event) => {
    const id = event.detail?.run?.id, before = heard;
    if (!id || id === before) return;
    heard = id;
    if (runOf(shown?.graph) === id) { strayed = false; return; }
    const one = grownIn(all.filter((entry) => entry.area === here), id);
    strayed = !one && Boolean(before || new URLSearchParams(window.location.search).get('run') === id);
    if (!before) return;
    if (one && one !== shown) { shown = one; render(); window.rushTreeView?.open(runOf(one.tree)); }
  });

  // A run's plain name, for the pickers of other pages. Undefined when no study lists it.
  window.rushLabNames = (runId) => {
    for (const one of all) {
      for (const step of one.steps) {
        if (step.records?.some((r) => r.id === runId) || step.run_id === runId) return { name: title(one), label: label(one), side: one.side };
        const failed = step.earlier_tries?.some((t) => t.records.some((r) => r.id === runId));
        if (failed) return { name: `${title(one)}, first try`, label: `${title(one)}, first try · ${shortDay(one.record.started_at)} · stopped`, side: one.side };
      }
    }
    return undefined;
  };

  host.innerHTML = '<p role="status">Loading the experiments…</p>';
  host.hidden = false;
  const asking = simpleQuestion(here);
  // The pickers of runs, policy-graph.js and tree-view.js wait for this before they open.
  window.rushLabExperiment = window.rushStudies.catch(() => null).then((data) => {
    take(data);
    loaded = true;
    const asked = new URLSearchParams(window.location.search);
    const mine = all.filter((one) => one.area === here), kind = window.location.hash?.startsWith('#policy-tree') ? 'tree' : 'graph';
    const has = (one) => one[kind] && !(kind === 'graph' && one.borrowed);
    shown = grownIn(mine, asked.get('run')) || grownIn(mine, asked.get('tree'))
      || mine.find((one) => has(one) && worthOpening(one, kind)) || mine.find(has) || mine.find((one) => one.tree) || mine[0] || null;
    render();
    asking.then((words) => { question = words; answered = true; renderEmpty(); });
    return shown && { graph: runOf(shown.graph), tree: runOf(shown.tree) };
  });
})();
