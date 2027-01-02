// Prompt lab, Audit part: how the selected run grew the policy, and the trail behind each change.
//
// Two blocks, above the net change list that experiment.js renders:
//   growth lanes  one column per cycle: the panel's macro F1 on the test set, the policy version
//                 in force, how many guidelines it has and how long its prompt is, the evidence the
//                 cycle saw, the gate's decision and the cost. A column is a button: it picks the
//                 cycle for the whole lab (graph, net change list and the case file below).
//   case file     the selected cycle, step by step: the training batch, the wrong answers that
//                 became evidence, the drafter's edit with its diff, the gate's decision with its
//                 rationale, the effect on each judge, then review, cost and the record's ids.
//
// The run comes from experiment.js (window.rushRunAudit). Every request here is a GET.
// Nothing starts a run, records a review or posts to the API.
(function () {
  'use strict';

  const host = document.getElementById('labAudit');
  // Above the trail, so that it shows beside the graph as well.
  const keptImages = document.getElementById('keptImages');
  if (!host) return;

  const api = () => window.rushRunAudit || null;
  const MINUS = '\u2212';
  const state = { sig: '', growthSig: '', token: 0, sizes: new Map(), resize: null, titles: new Map(), tradeWho: 'system', tradeTol: 0.03 };
  // The recall-against-false-positives plot can be drawn in more than one place: the Audit here
  // and the Run page's learning curve (mountTrade below). Each place has its own root and state.
  // A place can bring a run of its own (source), the words for what a step adds and for the whole
  // (thing, whole), and what a step learned from what (tell). The tree does (tree-steps.js).
  const MAIN = { root: host, st: state, idp: 'audit', opens: 'its trail', thing: 'edit', whole: 'policy' };
  const apiOf = (ctx) => (ctx.source ? ctx.source() : api());

  const DECISION = {
    accept: ['Kept', 'is-kept'],
    skip: ['Not kept', 'is-dropped'],
    reject: ['Rejected', 'is-dropped']
  };
  const METRIC_WORDS = { macro_f1: 'macro F1', accuracy: 'accuracy', macro_fpr: 'false positive rate', macro_fnr: 'false negative rate', recall_fpr: 'recall and false positive rate' };

  // "test_system_macro_f1" in words.
  function metricLabel(name) {
    const text = String(name || '');
    const m = /^(test|train|validation)_(system|[a-z0-9.-]+)_(.+)$/.exec(text);
    if (!m) return text.replace(/_/g, ' ') || 'gate metric';
    const who = m[2] === 'system' ? 'panel' : m[2];
    // Data keys keep their old names: "test" is the validation set (the gate's), "validation" the benchmark.
    const set = { test: 'validation set', train: 'training set', validation: 'benchmark (test)' }[m[1]];
    return `${METRIC_WORDS[m[3]] || m[3].replace(/_/g, ' ')} of the ${who} on the ${set}`;
  }

  // Runs from July 2026 record the baseline (k 0) as "open": it is the baseline all the same.
  const closed = (exp) => (exp?.cycles || []).filter((c) => typeof c.k === 'number' && (c.k === 0 || c.status !== 'open'));
  const versionOf = (generator) => {
    const text = String(generator || '');
    const cut = text.lastIndexOf('.v');
    return cut >= 0 ? text.slice(cut + 1) : '';
  };
  const tokensShort = (n) => (n === null || n === undefined ? '—' : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));
  const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;

  // The panel's metric for the policy in force after a cycle. The run records it as the cycle's
  // "test" scores once the gate has decided (the candidate's when the edit was kept). k=0 is the
  // baseline. A cycle's "before" is therefore the previous cycle's "test".
  function inForce(c, scorer = 'system', metric = 'macro_f1') {
    const value = c?.metrics?.test?.[scorer]?.[metric];
    return typeof value === 'number' ? value : null;
  }
  const candidate = (c, scorer = 'system', metric = 'macro_f1') => {
    const value = c.metrics?.test_candidate?.[scorer]?.[metric];
    return typeof value === 'number' ? value : null;
  };

  // Recall and false positive rate are what the gate is moving to: F1 can hide a
  // rising false positive rate behind a climbing recall. On a two-class set the rates are the positive
  // class's (gen_ai: how many generated images were caught, how many real ones were flagged); the
  // macro rates of a two-class set are equal by construction and would hide that. Otherwise macro.
  const NEGATIVE = /^(?:not|non|no)[_-]|^(?:real|human|authentic|benign|safe|negative|clean)$/i;
  function positiveClass(exp) {
    for (const c of closed(exp)) {
      for (const set of [c.metrics?.test, c.metrics?.test_candidate]) {
        const keys = Object.keys(set?.system?.per_class || {});
        if (keys.length !== 2) continue;
        const neg = keys.filter((key) => NEGATIVE.test(key));
        return neg.length === 1 ? keys.find((key) => key !== neg[0]) : null;
      }
    }
    return null;
  }
  function rates(scores, cls) {
    if (!scores) return { recall: null, fpr: null, n: null };
    const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
    const pc = cls ? scores.per_class?.[cls] : null;
    return pc
      ? { recall: num(pc.recall), fpr: num(pc.fpr), n: num(scores.n), ties: Boolean(scores.n_decided) }
      : { recall: num(scores.macro_recall), fpr: num(scores.macro_fpr), n: num(scores.n), ties: Boolean(scores.n_decided) };
  }
  // What a class holds, in words: “AI images”, not “gen ai”.
  const classItems = (cls) => ({ gen_ai: 'AI images', not_gen_ai: 'real photos' }[cls] || `“${cls.replace(/_/g, ' ')}” items`);
  const rateNames = (cls) => (cls
    ? { recall: `Recall of ${classItems(cls)}`, fpr: `False positive rate of ${classItems(cls)}`, short: classItems(cls) }
    : { recall: 'Macro recall', fpr: 'Macro false positive rate', short: 'macro' });

  // A run can ask again about every image an edit changed and add up the right answers of all readings
  // (--sum-readings). Good and bad are then the images right more often and less often.
  const summed = (s) => typeof s?.gain === 'number' && s.readings > 1;
  const gained = (s) => `${plural(Math.abs(s.gain), 'right answer')} ${s.gain < 0 ? 'lost' : 'gained'} over ${s.readings} readings`;
  const movedWords = (s, good, bad, thing) => (summed(s)
    ? good + bad === 0 ? `No ${thing} was right more or less often over ${s.readings} readings`
      : `${plural(good, thing)} right more often, ${bad} less often, ${gained(s)}`
    : good + bad === 0 ? `No answer on any ${thing} changed` : `${plural(good, thing)} turned right, ${bad} turned wrong`);
  // How a draft or question did on the training images, and what the first reading showed on its own.
  const trainingWords = (s) => `${movedWords(s, s.flips_good || 0, s.flips_bad || 0, 'training image')}.${s.first_reading?.good + s.first_reading?.bad > 0
    ? ` The first reading alone showed ${s.first_reading.good} and ${s.first_reading.bad}.` : ''}`;

  // Every draft of one iteration, how its check on the training images went, and what the drafter was
  // shown before it wrote the next one.
  function draftsHtml(c, esc) {
    const screens = c?.draft_screen?.screens || [];
    const refused = (c?.draft_validation || []).flatMap((item) => item.refused || []);
    if (!screens.length && !refused.length) return '';
    return `<ul class="audit-drafts">${screens.map((s) => {
      const names = (s.learned || []).map((l) => titled(l.title)).filter(Boolean).join(', ');
      const saw = s.counterexample_ids?.length;
      return `<li><b>Draft ${esc(s.attempt)}${names ? `: ${esc(names)}` : ''}</b> <span class="ui-chip${s.pass ? ' ui-chip--good' : ''}">${s.pass ? 'passed training' : 'failed training'}</span>
        <small>${trainingWords(s)}${saw ? ` The drafter then saw ${saw === 1 ? 'the one it broke' : `${saw} of those it broke`}: ${s.counterexample_ids.map(esc).join(', ')}.` : ''}</small></li>`;
    }).join('')}${refused.map((why) => `<li><b>Reply turned down and asked again</b><small>${esc(why)}</small></li>`).join('')}</ul>`;
  }

  function structureCheck(c) {
    const attempts = Array.isArray(c?.draft_validation) ? c.draft_validation : [];
    const combined = c?.stack_gate?.validation_errors;
    if (!attempts.length && !combined?.length) return '';
    const labels = {
      unsafe_file: 'invalid file name', invalid_frontmatter: 'malformed header',
      duplicate_key: 'duplicate header field', missing_metadata: 'missing header field',
      invalid_metadata: 'invalid header field', metadata_changed: 'changed node metadata',
      node_identity: 'changed node identity', missing_decision: 'missing decision rule',
      invalid_edge: 'invalid graph connection', dangling_link: 'link to a missing node',
      parent_cycle: 'circular parent links', missing_parent_edge: 'missing link to the parent',
      hidden_comment: 'hidden comment', judge_metadata: 'judge or training details in the rule'
    };
    const describe = codes => Array.isArray(codes) && codes.length
      ? codes.map(k => Object.hasOwn(labels, k) ? labels[k] : 'invalid policy structure').join(', ')
      : 'invalid policy structure';
    const clean = attempts.length && attempts.every(item => item.passed);
    return [...clean ? [attempts.length === 1 ? 'Its draft passed structure checks.' : `All ${attempts.length} drafts passed structure checks.`]
      : attempts.map((item, i) => item.passed
        ? `Draft ${i + 1} passed structure checks.`
        : `Draft ${i + 1} was rejected before scoring (${describe(item.errors)}).`),
      ...(combined?.length ? [`Combined edit rejected (${describe(combined)}).`] : [])].join(' ');
  }

  // A cycle that ended early says why in c.error. In words, for the lanes (short) and the case file.
  function failure(c) {
    const text = String(c?.error || '');
    if (!text) return null;
    if (/failed structural validation/i.test(text)) return {short: 'invalid structure',
      long: structureCheck(c) || 'The edit failed structure checks before scoring.'};
    if (/^drafter_error:/.test(text)) return { short: 'drafter failed', long: `The drafter's answer could not be used (${text.replace(/^drafter_error:\s*/, '')}), so the iteration was skipped.` };
    if (/no effective changes/.test(text)) return { short: 'no change applied', long: 'The drafter proposed no change that could be applied, so the iteration was skipped.' };
    if (/train run scoring failed/.test(text)) return { short: 'scoring failed', long: 'Scoring the training batch failed, so the iteration was skipped before any edit.' };
    const [, tries, reason] = text.match(/^no draft passed the training screen in (\d+) attempt\(s\): (.+)$/) || [];
    if (tries) {
      const why = ruleWords(reason);
      return { short: 'failed on training', long: tries === '1' ? `Its draft did not pass the check on the training images. ${why}`
        : `None of its ${tries} drafts passed the check on the training images. The last one: ${why.charAt(0).toLowerCase()}${why.slice(1)}` };
    }
    const said = ruleWords(text);
    if (/when it was tried out$/.test(text)) return { short: 'none good enough', long: said };
    return { short: c.status === 'stopped' ? 'stopped' : 'failed', long: `The iteration ended early: ${text}` };
  }

  // The recall and FPR gate (since 2026-12-20) records gate.objective "recall_fpr", both rates before
  // and after on the images both versions decided, the slack each may move the wrong way, and the
  // same check against the run's starting policy. Older runs have no objective: the F1 rule.
  const rateGate = (g) => (g && g.objective === 'recall_fpr' ? g : null);
  const rateDigits = RushRateAxes.digits;
  // Since PR 7's 54a525d the gate counts every test image by default (gate.basis "all"; an image the
  // panel leaves undecided counts as not flagged). Older records have no basis: "common", the images
  // both versions decided.
  const gateBasis = (g) => (g?.basis || g?.comparison?.basis || 'common');
  function comparedKv(a, g) {
    const cmp = g?.comparison || {};
    if (!(cmp.n_expected || cmp.n_common)) return '';
    if (gateBasis(g) === 'all') {
      return `<span class="audit-kv" title="Every validation image counts. One the panel left undecided, because the judges tied, counts as not flagged: a miss if it is positive, no false alarm if not."><i>Counted</i><b>all ${a.esc(cmp.n_common ?? cmp.n_expected)} images</b><small>undecided count as not flagged</small></span>`;
    }
    return `<span class="audit-kv" title="Validation images both the policy in force and the candidate decided"><i>Compared on</i><b>${a.esc(cmp.n_common ?? '—')}${cmp.n_expected ? ` of ${a.esc(cmp.n_expected)}` : ''} images</b><small>both versions decided</small></span>`;
  }
  // From the first gate decision or, where no draft got that far, from the run's settings.
  const runRateGate = (exp) => closed(exp).map((c) => rateGate(c.gate)).find(Boolean) || rateGate({
    objective: exp.gate_objective, basis: exp.gate_basis, recall_tol: exp.gate_recall_tol, fpr_tol: exp.gate_fpr_tol,
    abs_tol: exp.gate_abs_tol, rel_tol: exp.gate_rel_tol, min_items: exp.gate_min_items
  });
  // The gate's reason as the run recorded it, in words and points (the record uses fractions).
  // Since PR 7's d1f5bd0 a failed gate lists every failed check, joined by "; ".
  function ruleWords(reason) {
    const parts = String(reason || '').split(/;\s+/).map((part) => part.trim()).filter(Boolean);
    return parts.map((part) => ruleWord(part, parts.length === 1)).join(' ');
  }
  function ruleWord(text, alone) {
    if (!text) return '';
    if (!alone && /^drifted past the tolerance against the run's starting policy$/i.test(text)) return 'It also drifted past the tolerance against the policy the run started from.';
    const pts = (v) => `${+(Number(v) * 100).toFixed(2)} points`;
    const moved = text.match(/^(recall fell|fpr rose) (\d*\.?\d+)( in the first reading of all images)?, more than its tolerance (\d*\.?\d+)$/i);
    if (moved) return `${/^recall/i.test(moved[1]) ? 'Recall fell' : 'False positives rose'} ${pts(moved[2])}${moved[3] || ''}, more than its tolerance of ${pts(moved[4])}.`;
    const own = text.match(/^(\d+) training image\(s\) went wrong to right and (\d+) right to wrong$/);
    if (own) return `${plural(Number(own[1]), 'training image')} went from wrong to right and ${own[2]} from right to wrong.`;
    const undone = text.match(/^(\d+) answer\(s\) on its own training images changed, and further readings took every change back$/);
    if (undone) return `${plural(Number(undone[1]), 'answer')} changed there at first, and further readings took every change back.`;
    // The same in a run that adds up the right answers of several readings, at the gate and in training.
    const sum = text.match(/^(could be chance: )?(\d+) (training )?image\(s\) were right more often and (\d+) less often, ([+-]\d+) right answers over (\d+) readings(?: \(p (\d*\.?\d+)(?: > (\d*\.?\d+))?\))?$/);
    if (sum) {
      const [, chance, good, training, bad, gain, readings, p, alpha] = sum;
      const counts = movedWords({ gain: Number(gain), readings: Number(readings) }, Number(good), Number(bad), `${training || ''}image`);
      const limit = p && ` (p ${Number(p) > 0 ? +Number(p).toFixed(4) : 'below 0.001'}${alpha ? `, more than the ${+Number(alpha).toFixed(4)} allowed` : ''})`;
      return `${chance ? 'Could be chance: ' : ''}${counts}${limit || ''}.`;
    }
    // The training check since December 23 also says how sure the gain is on images the writer never saw.
    const [, seen, sure, ownP, ownLimit] = text.match(/^(\d+ training image\(s\) .+ readings), (more than|could be) chance on the images its writer was not shown \(p (\d*\.?\d+), limit (\d*\.?\d+)\)$/) || [];
    if (seen) return `${ruleWord(seen, alone)} On the images it was not made from, ${sure === 'could be' ? 'the gain could be chance' : 'the gain is more than chance'} (p ${Number(ownP) > 0 ? +Number(ownP).toFixed(4) : 'below 0.001'}, limit ${+Number(ownLimit).toFixed(4)}).`;
    // A rule written for one kind of mistake is judged on the images that changed to or from that answer.
    const about = text.match(/^of those that changed to or from (\S+), (\d+) and (\d+), ([+-]\d+)(?:, (more than|could be) chance on the images its writer was not shown)?(?: \(p (\d*\.?\d+)(?:(?:, limit| >) (\d*\.?\d+))?\))?$/);
    if (about) {
      const [, label, better, worse, gain, sure, p, limit] = about, answer = answerWord(label);
      const odds = p && `p ${Number(p) > 0 ? +Number(p).toFixed(4) : 'below 0.001'}${limit ? `, limit ${+Number(limit).toFixed(4)}` : ''}`;
      return `Of the images whose answer changed to or from “${answer}”, ${better} got better and ${worse} worse, ${gain} right answers${sure || !odds ? '' : ` (${odds})`}.${
        sure ? ` On the images it was not made from, ${sure === 'could be' ? 'the gain could be chance' : 'the gain is more than chance'} (${odds}).` : ''}`;
    }
    const few = text.match(/^no (rule|question) set (\d+) more answers right than wrong when it was tried out$/);
    if (few) return `No ${few[1]} fixed at least ${few[2]} more answers than it broke when it was tried out.`;
    const known = {
      'the edit changed no answer on its own training images': 'It changed no answer there.',
      'neither rate regressed past its tolerance and at least one improved': 'Neither rate moved past its tolerance, and at least one improved.',
      'neither recall nor fpr improved': 'Neither recall nor false positives improved.',
      "drifted past the tolerance against the run's starting policy": 'Within the tolerance of the step before, but past it against the policy the run started from.',
      'recall or fpr could not be measured on the common gate items': 'Recall or false positives could not be measured on the images both versions decided.'
    };
    const said = known[text.toLowerCase()];
    if (said) return said;
    // The paired flip check (PR 7's 050ab2e): on a pass it adds the counts, on a fail it says "could be chance".
    const flip = text.match(/^(could be chance: )?(\d+) image\(s\) went wrong to right and (\d+) right to wrong \(sign test p (\d*\.?\d+)(?: > (\d*\.?\d+))?\)$/i);
    if (flip) {
      const [, chance, good, bad, p, alpha] = flip;
      const imgs = (v) => (v === '0' ? 'none' : v === '1' ? 'one image' : `${v} images`);
      const counts = `${imgs(good)} went from wrong to right and ${bad === '0' ? 'none' : bad} from right to wrong`;
      return chance
        ? `Could be chance: ${counts} (sign test p ${+Number(p).toFixed(4)}, more than the ${+Number(alpha || 0).toFixed(4)} allowed).`
        : `The images it changed lean right: ${counts} (sign test p ${Number(p) > 0 ? +Number(p).toFixed(4) : 'below 0.001'}).`;
    }
    return `${text.charAt(0).toUpperCase()}${text.slice(1)}${/[.!?]$/.test(text) ? '' : '.'}`;
  }
  // Each rate's slack is the largest of: its fixed amount (gate.recall_tol / gate.fpr_tol, since PR 7's
  // e7f1e44, 0.03 by default), rel_tol x the value before (0.05 in the first runs, now off),
  // abs_tol, and min_items images' worth of the rate (a534abf).
  function tolTerms(g, which) {
    const r = g?.rule || {};
    const pick = (k) => (typeof g?.[k] === 'number' ? g[k] : typeof r[k] === 'number' ? r[k] : 0);
    return { fixed: Math.max(pick(which === 'recall' ? 'recall_tol' : 'fpr_tol'), pick('abs_tol')), rel: pick('rel_tol'), items: pick('min_items') };
  }
  function tolWords(g) {
    const say = (t) => {
      const parts = [
        t.fixed > 0 ? `${+(t.fixed * 100).toFixed(2)} points` : '',
        t.rel > 0 ? `${+(t.rel * 100).toFixed(2)}% of the value before` : '',
        t.items > 0 ? `${t.items === 1 ? "one image's" : `${t.items} images'`} worth` : ''
      ].filter(Boolean);
      if (!parts.length) return 'nothing';
      return parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(', ')} or ${parts[parts.length - 1]}, whichever is more`;
    };
    const rs = say(tolTerms(g, 'recall'));
    const fs = say(tolTerms(g, 'fpr'));
    return rs === fs ? { both: rs } : { recall: rs, fpr: fs };
  }
  const tolLabel = (g) => {
    const t = tolWords(g);
    const w = (x) => x.replace(/, whichever is more$/, ' (whichever is more)');
    return t.both ? `${w(t.both)}, for each rate` : `recall ${w(t.recall)}; false positives ${w(t.fpr)}`;
  };

  // The paired flip check (PR 7's 050ab2e, gate.flips, gate.flip_alpha, gate.rule.flip_*): the validation
  // images whose right or wrong answer the edit changed, and a one-sided sign test that more went right
  // than a coin flip would give. Older records have none of it.
  function flipFacts(g) {
    const f = g?.flips;
    if (!f || typeof f !== 'object' || typeof f.good !== 'number' || typeof f.bad !== 'number') return null;
    const r = g.rule || {};
    const alpha = typeof g.flip_alpha === 'number' ? g.flip_alpha : typeof r.flip_alpha === 'number' ? r.flip_alpha : null;
    const checked = typeof r.flip_checked === 'boolean' ? r.flip_checked : alpha !== null && alpha < 1;
    const p = typeof f.sign_p === 'number' ? f.sign_p : typeof r.flip_p === 'number' ? r.flip_p : null;
    const ok = typeof r.flip_ok === 'boolean' ? r.flip_ok : null;
    // On two classes the kinds have names: a positive fixed is a miss caught, a negative fixed a false alarm removed.
    const by = f.by_truth && typeof f.by_truth === 'object' ? f.by_truth : {};
    const named = String(g.comparison?.rates_basis || '').match(/positive class (.+)$/i);
    const pos = named ? named[1].trim() : null;
    let split = null;
    if (pos) {
      const row = (key) => ({ good: Number(by[key]?.good) || 0, bad: Number(by[key]?.bad) || 0 });
      const neg = Object.keys(by).filter((key) => key !== pos).reduce((sum, key) => ({ good: sum.good + row(key).good, bad: sum.bad + row(key).bad }), { good: 0, bad: 0 });
      split = { pos: row(pos), neg };
    }
    // A rule for one kind of answer is tested on the images that changed to or from that answer. Its
    // p value then says nothing about the others, where more can be lost than was gained.
    const about = typeof f.about?.label === 'string' && f.about.good + f.about.bad < f.good + f.bad ? f.about.label : null;
    return { good: f.good, bad: f.bad, p, alpha, checked, ok, split, about, lost: summed(f) && f.gain <= 0, sum: summed(f) ? f : null };
  }
  const titled = (title) => window.rushStudyFormat?.titled(title) ?? String(title || '');
  const answerWord = (label) => ({ gen_ai: 'AI', not_gen_ai: 'real photo' }[label] || label.replace(/_/g, ' '));
  const pText = (v) => (v < 0.0001 ? 'below 0.0001' : String(+v.toFixed(4)));
  function flipsKv(g, esc = String) {
    const f = flipFacts(g);
    if (!f) return '';
    const n = (v, one, many) => `${v} ${v === 1 ? one : many}`;
    const sub = (parts) => { const said = parts.filter(Boolean).join(' · '); return said ? ` <span class="audit-kv-sub">${esc(said)}</span>` : ''; };
    const kinds = f.sum
      ? { caught: ['caught more often'], spared: ['flagged less often'], missed: ['missed more often'], flagged: ['flagged more often'] }
      : { caught: ['miss caught', 'misses caught'], spared: ['false alarm removed', 'false alarms removed'], missed: ['new miss', 'new misses'], flagged: ['new false alarm', 'new false alarms'] };
    const kind = (v, [one, many = one]) => (v ? n(v, one, many) : '');
    const goodSub = f.split ? sub([kind(f.split.pos.good, kinds.caught), kind(f.split.neg.good, kinds.spared)]) : '';
    const badSub = f.split ? sub([kind(f.split.pos.bad, kinds.missed), kind(f.split.neg.bad, kinds.flagged)]) : '';
    const need = f.checked && f.alpha !== null ? `, needs ${pText(f.alpha)} or less` : '';
    const verdict = !f.checked ? '<span class="audit-ok">not checked</span>'
      : f.ok && f.lost ? '<span class="audit-ok is-bad" title="Over all images it gained no right answers">no gain over all images</span>'
      : f.ok === true ? '<span class="audit-ok is-ok" title="More went right than chance would give">passes</span>'
        : f.ok === false ? '<span class="audit-ok is-bad" title="As many could have gone right by chance">could be chance</span>' : '';
    if (f.sum) {
      const how = `Each changed image was asked ${f.sum.readings} times before and after. The gate adds up the right answers gained or lost in each request and asks whether chance alone could give that.`;
      return `<span class="audit-kv" title="${esc(how)}"><i>Images it changed</i><b>${f.good} right more often${goodSub}</b><b>${f.bad} right less often${badSub}</b><small>${esc(gained(f.sum))}${f.sum.requests ? `, in ${n(f.sum.requests, 'request', 'requests')}` : ''}. ${f.p !== null ? `p ${esc(pText(f.p))}${f.about ? ` for the ${f.sum.about.good + f.sum.about.bad} that changed to or from “${esc(answerWord(f.about))}”` : ''}${esc(need)} ` : ''}${verdict}</small></span>`;
    }
    const title = `The validation images whose answer this edit changed. A one-sided sign test asks whether more went from wrong to right than a coin flip would give${f.checked && f.alpha !== null ? `; the gate needs p of ${pText(f.alpha)} or less (four fixed and none broken give 0.0625, three and none 0.125)` : '; this run did not require it'}.`;
    return `<span class="audit-kv" title="${esc(title)}"><i>Images it changed</i><b>${f.good} wrong → right${goodSub}</b><b>${f.bad} right → wrong${badSub}</b><small>${f.p !== null ? `sign test p ${esc(pText(f.p))}${esc(need)} ` : ''}${verdict}</small></span>`;
  }

  // The gate's re-ask (PR 7 fbf2d58): the images the edit changed were labeled again, and the counts
  // above are after that. The first reading can tell another story (earlier preview, 2026-12-20: four of
  // five edits passed the sign test on the first reading and failed it after the re-ask).
  function reaskKv(c, esc = String) {
    const r = c?.gate_reask;
    const first = r?.first_reading;
    const n = Number.isInteger(r?.scored_images) ? r.scored_images : Array.isArray(r?.ids) ? r.ids.length : null;
    const context = r?.context_images_per_pass;
    const groups = r?.grouping === 'original_mixed' && Number.isInteger(context)
      ? `<span class="audit-kv"><i>Original image groups</i><b>${plural(context, 'image')} for context only</b><small>Per judge, per pass. Only cases where panel correctness changed were scored again.</small></span>`
      : '';
    if (!first || typeof first.good !== 'number' || typeof first.bad !== 'number') return groups;
    const sum = r.counts === 'sum';
    const p = typeof first.sign_p === 'number' ? ` · ${sum ? '' : 'sign test '}p ${pText(first.sign_p)}` : '';
    const reads = typeof r.repeats === 'number' ? `${r.repeats} more reading${r.repeats === 1 ? '' : 's'}` : 'more readings';
    const detail = n === null ? reads : `${plural(n, 'image')} scored again, ${reads} per policy`;
    return `<span class="audit-kv" title="Judges can change their answers. The gate rechecked changed answers under both policies and ${sum ? 'added up the right answers of all readings' : 'counted each judge’s majority answer'}.">
      <i>First reading, before asking again</i><b>${first.good} wrong → right</b><b>${first.bad} right → wrong</b>
      <small>${esc(detail + p)}</small></span>${groups}`;
  }

  // How the run's gate decided, from its mode. Unknown modes are named as recorded.
  function gateRule(exp) {
    // Display name where the page has one ("GPT-5.5 (low)"), as the other pages say it.
    const named = exp.gate_model && window.rushRunPicker?.modelName ? window.rushRunPicker.modelName(exp.gate_model) : '';
    const agent = named || String(exp.gate_model || 'the gate agent').split('/').pop();
    const rg = runRateGate(exp);
    if (rg && exp.gate_mode !== 'off' && exp.gate_mode !== 'agent_only') {
      return {
        sentence: `An edit was kept when ${(() => { const t = tolWords(rg); const w = (x) => x.replace(/, whichever is more$/, ' (whichever is more)'); return t.both ? `recall fell and false positives rose by no more than ${w(t.both)}` : `recall fell by no more than ${w(t.recall)} and false positives rose by no more than ${w(t.fpr)}`; })()}, one of the two got better, and the same held against the policy the run started from${(() => {
          const f = closed(exp).map((c) => flipFacts(c.gate)).find(Boolean);
          const alpha = f ? f.checked && f.alpha : exp.gate_flip_alpha < 1 && exp.gate_flip_alpha;
          return !alpha ? '' : exp.sum_readings
            ? `; each image it changed was asked ${exp.gate_reask + 1} times before and after, and the right answers it gained had to be more than chance would give (p ${pText(alpha)} or less)`
            : `; the images it changed also had to lean right, more from wrong to right than chance would give (sign test p ${pText(alpha)} or less)`;
        })()}${exp.gate_mode === 'agent' ? `, and ${agent} agreed` : ''}.`,
        metricDecides: true
      };
    }
    switch (exp.gate_mode) {
      case 'off': return { sentence: 'The gate was off, so every edit was applied.', metricDecides: false };
      case 'metric_only': return { sentence: 'An edit was kept only when the gate metric improved.', metricDecides: true };
      case 'agent_only': return { sentence: `${agent} decided each edit alone; the metric was recorded for it, not required.`, metricDecides: false };
      case 'agent': case undefined: case null: case '':
        return { sentence: `An edit was kept when the gate metric improved and ${agent} agreed.`, metricDecides: true };
      default: return { sentence: `The gate ran in mode ${String(exp.gate_mode).replace(/_/g, ' ')}.`, metricDecides: true };
    }
  }

  // ---- prompt length per version ------------------

  function versionSize(area, version) {
    const key = `${area}/${version}`;
    if (state.sizes.has(key)) return state.sizes.get(key);
    const q = `area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`;
    const bust = (url) => (window.cacheBust ? window.cacheBust(url) : url);
    const promise = Promise.all([
      window.rushApiGetJson ? window.rushApiGetJson(`/api/policy/graph?${q}`).catch(() => null) : null,
      fetch(bust(`/api/policy/render?${q}&render=full`)).then((r) => (r.ok ? r.text() : '')).catch(() => '')
    ]).then(([graph, text]) => {
      // The render opens with "… · 20367 chars (~5091 tokens)".
      const m = /\(~([\d,]+) tokens\)/.exec(String(text).slice(0, 400));
      (graph?.nodes || []).forEach((node) => { if (node?.id && node.title) state.titles.set(node.id, titled(node.title)); });
      const size = {
        tokens: m ? Number(m[1].replace(/,/g, '')) : (text ? Math.round(text.length / 4) : null)
      };
      if (size.tokens === null) state.sizes.delete(key); // retry later
      return size;
    });
    state.sizes.set(key, promise);
    return promise;
  }

  // ---- the head ----------------------------------------------------------------

  // With no kept edit each gate labels the same policy again; how far its recall moved between those
  // readings is the run's noise, worth seeing beside the gate's tolerance.
  function spreadFact(a, exp, grew) {
    if (grew) return '';
    const before = closed(exp).map((c) => rateGate(c.gate)).filter((g) => g && typeof g.recall_before === 'number').map((g) => g.recall_before);
    if (before.length < 2) return '';
    const lo = Math.min(...before);
    const hi = Math.max(...before);
    if (hi - lo < 1e-9) return '';
    return `<span class="audit-fact audit-fact--wrap" title="Each iteration's gate measured the starting policy again beside its edit: on another set of images, or after asking the judges again about the images that edit changed. Its recall moved this much with no change to the policy."><i>Same policy, each gate's reading</i><b>${a.fmtPct(lo)} to ${a.fmtPct(hi)}</b><small>recall in ${before.length} iterations</small></span>`;
  }

  function headHtml(a, exp, cycles) {
    const { esc, flowHtml, fmtPct, fmtUsd, deltaChip } = a;
    const edits = cycles.filter((c) => c.k > 0);
    // A stacked draft (PR 7 --stack-size) is judged with its stack in a later cycle: it counts as
    // kept or not kept by that verdict, and as waiting until then. Not kept: the gate said no.
    // Ended early: the cycle stopped or failed before any gate judged its draft.
    const judged = (c) => Boolean(c.gate?.decision) || (c.status === 'stacked' && Boolean(c.stack_outcome));
    const isKept = (c) => c.status === 'accepted' || c.stack_outcome === 'kept';
    const kept = edits.filter(isKept).length;
    const dropped = edits.filter((c) => !isKept(c) && judged(c)).length;
    const waiting = edits.filter((c) => c.status === 'stacked' && !c.stack_outcome).length;
    const idle = edits.filter((c) => c.status === 'no_misalignments').length;
    const early = edits.filter((c) => !isKept(c) && !judged(c) && !(c.status === 'stacked' && !c.stack_outcome)).length - idle;
    const first = cycles[0];
    const last = cycles[cycles.length - 1];
    // A stopped or failed last cycle can lack scores: read the last cycle that has them.
    const scored = [...cycles].reverse().find((c) => c.metrics?.test?.system) || last;
    const startVersion = exp.base_version || 'v0.1';
    const endVersion = a.versionInForceAfter(last.k);
    const cls = positiveClass(exp);
    const names = rateNames(cls);
    const grew = endVersion !== startVersion;
    let rStart = rates(first.metrics?.test?.system, cls);
    let rEnd = rates(scored.metrics?.test?.system, cls);
    let byGate = '';
    // The last kept cycle's gate scored the start and the edit it kept side by side, with the same
    // judges and images (rule.anchor). Other stored numbers can come from different panels (a judge
    // left out of the vote mid-run) or other images, so they do not make a start-to-end change.
    const same = grew && a.likeForLike ? a.likeForLike(exp) : null;
    const measured = gateMeasured(exp);
    const panel = a.panelLeftOut ? a.panelLeftOut(exp) : null;
    if (same) {
      rStart = same.start; rEnd = same.end;
      byGate = `, the start and the policy in force scored side by side by iteration ${same.k}'s gate`;
    } else if (measured) {
      rStart = measured.start; rEnd = grew ? measured.end : { recall: null, fpr: null };
      byGate = grew ? ', as the gate measured them' : ', as the first gate measured the starting policy';
    } else if (!grew || (panel && !panel.same(first.k, scored.k))) {
      rEnd = { recall: null, fpr: null };
    }
    const open = exp.status === 'running' ? (exp.cycles || []).filter((c) => c.k > 0 && c.status === 'open').length : 0;
    // A graph of pairs begins with a step of the program itself. Only what came after it was learned in words.
    const look = edits.find((c) => c.status === 'accepted' && a.pairsAdded?.(c)), held = look ? a.policyParts(endVersion) : null;
    const title = held && !held.rules ? `It kept <em>no rule</em> in ${plural(edits.length, 'iteration')}`
      : grew ? `It <em>learned</em> ${esc(held?.rules || a.policyName(endVersion))} in ${plural(edits.length, 'iteration')}`
        : `It kept <em>nothing</em> in ${plural(edits.length, 'iteration')}`;
    const writes = look ? `In iteration ${esc(look.k)} every image in doubt between two answers is read again, next to the labeled images of both answers that look most like it. The graph notes these doubts as ${esc(a.pairsAdded(look))}, with their hard cases. After that the drafter writes rules from the mistakes that are left. Each change stays only if it also helps on validation images.`
      : `Each iteration, ${exp.writers === 0 && exp.pool ? 'the program itself puts labeled training images together as a change' : 'the drafter writes a change from the judges’ mistakes on training images'}. The change stays only if it also helps on validation images.`;
    const gate = `${esc(gateRule(exp).sentence)}${open ? ` ${plural(open, 'iteration')} still running.` : ''}`;
    const flow = (name, b, v, lowerBetter, title) => (b === null ? ''
      : v === null ? `<span class="audit-fact" title="${esc(title)}"><i>${esc(name)}${grew ? '' : ' at the start'}</i><b>${fmtPct(b, rateDigits(b))}</b></span>`
        : `<span class="audit-fact" title="${esc(title)}"><i>${esc(name)}</i><b>${flowHtml(fmtPct(b, rateDigits(b, v)), fmtPct(v, rateDigits(b, v)))}</b>${deltaChip(b, v, { lowerBetter, digits: rateDigits(b, v) })}</span>`);
    const facts = [
      `<span class="audit-fact"><i>Kept</i><b>${kept}</b><small>of ${edits.length - idle}</small></span>`,
      dropped ? `<span class="audit-fact"><i>Not kept</i><b>${dropped}</b></span>` : '',
      waiting ? `<span class="audit-fact" title="Drafts that passed their training check and wait for the gate with the next drafts"><i>In a stack</i><b>${waiting}</b></span>` : '',
      early ? `<span class="audit-fact" title="Iterations that stopped or failed before any gate judged their draft"><i>Dropped early</i><b>${early}</b></span>` : '',
      idle ? `<span class="audit-fact" title="Iterations where the judges got every training image right, so there was nothing to edit"><i>Nothing to fix</i><b>${idle}</b></span>` : '',
      flow('Recall', rStart.recall, rEnd.recall, false, `${names.recall} of the panel (majority vote) on the validation set${byGate}: higher is better`),
      flow('False positives', rStart.fpr, rEnd.fpr, true, `${names.fpr} of the panel (majority vote) on the validation set${byGate}: lower is better`),
      spreadFact(a, exp, grew),
      typeof exp.cost_usd_total === 'number' ? `<span class="audit-fact"><i>Cost</i><b>${fmtUsd(exp.cost_usd_total)}</b></span>` : ''
    ].join('');
    return `<div class="audit-head">
        <div class="audit-head-copy">
          <p class="ui-kicker">Step by step${exp.dry_run ? ' · dry run' : ''}</p>
          <h3 class="audit-title" id="labAuditTitle">${title}</h3>
          <p class="audit-sub">${writes}</p>
          <details class="audit-exact"><summary>The exact check</summary><p>${gate}</p></details>
          ${a.leftOutWords && a.leftOutWords(exp).length ? `<p class="audit-note audit-panel-note">${a.leftOutWords(exp).map(esc).join(' ')}</p>` : ''}
        </div>
        <div class="audit-head-side">
          <div class="audit-facts">${facts}</div>
          <button type="button" class="ui-btn audit-download" data-audit-download="run" title="Save the run's full record, as this site serves it, as a JSON file">${a.icon('down')}Run record</button>
        </div>
      </div>`;
  }

  // ---- the growth lanes -----------------------------------------------------------

  const LANES = [
    ['policy', 'Policy', 'after the iteration'],
    ['size', 'Prompt', 'tokens'],
    ['evidence', 'Mistakes', 'training images'],
    ['gate', 'Check', 'the decision'],
    ['cost', 'Cost', 'of the iteration']
  ];

  function columnHtml(a, exp, cycles, c, index, selectedK) {
    const { esc, fmtUsd, fmtPct } = a;
    const base = c.k === 0;
    const kept = c.status === 'accepted';
    const version = a.versionInForceAfter(c.k);
    const gate = c.gate || {};
    const failed = failure(c);
    const [decision, decisionCls] = DECISION[gate.decision] || [c.status === 'stopped' ? 'Stopped' : failed ? (c.status === 'failed' ? 'Failed' : 'Skipped') : (base ? '' : '—'), failed ? 'is-dropped' : 'is-none'];
    const batch = (c.train_ids || []).length;
    const wrong = c.n_misaligned ?? (Array.isArray(c.anchors) && c.anchors.length ? c.anchors.length : null);
    const f1 = inForce(c);
    const stop = base ? 'is-base' : kept ? 'is-kept' : 'is-dropped';
    const label = base
      ? `Start, ${a.policyName(version)}`
      : `Iteration ${c.k}, ${decision ? decision.toLowerCase() : c.status}, ${a.policyName(version)} afterwards`;
    const cells = {
      policy: `<span class="audit-stop ${stop}" aria-hidden="true"></span><b>${esc(a.policyName(version))}</b>${!base && !kept ? '<small>same</small>' : ''}`,
      size: `<b data-audit-size="tokens" data-version="${esc(version)}">…</b><small data-audit-size="delta" data-version="${esc(version)}" data-prev="${esc(index ? a.versionInForceAfter(cycles[index - 1].k) : '')}"></small>`,
      evidence: base ? '<small>before any edit</small>' : (batch && wrong !== null ? `<b>${esc(wrong)}</b><small>${c.repeated_mistakes ? `in all ${esc(c.repeated_mistakes.readings)} readings` : `of ${esc(batch)}`}</small>` : '<small>—</small>'),
      gate: base ? '<small>—</small>' : `<b class="audit-decision ${decisionCls}">${esc(decision)}</b><small>${esc(gate.decided_by ? a.DECIDED_BY[gate.decided_by] || '' : failed?.short || '')}</small>`,
      cost: base ? baseCost(a, exp, cycles) : `<b>${typeof c.cost_usd === 'number' ? fmtUsd(c.cost_usd) : '—'}</b>`
    };
    return `<button type="button" class="audit-col ${stop}" data-audit-k="${esc(c.k)}" aria-pressed="${c.k === selectedK}"
        aria-label="${esc(label)}${f1 !== null ? `, panel macro F1 ${fmtPct(f1)}` : ''}">
        <span class="audit-col-head">${base ? 'Start' : `Iteration ${esc(c.k)}`}</span>
        <span class="audit-col-chart"></span>
        ${LANES.map(([key]) => `<span class="audit-cell audit-cell--${key}">${cells[key]}</span>`).join('')}
      </button>`;
  }

  // The run's total less its cycles: the baseline test run and the benchmark, which no cycle holds.
  function baseCost(a, exp, cycles) {
    const total = exp.cost_usd_total;
    const spent = cycles.reduce((sum, c) => sum + (c.k > 0 && typeof c.cost_usd === 'number' ? c.cost_usd : 0), 0);
    // While a run is running, or after it stopped, the total also holds the unfinished cycle.
    if (exp.status !== 'completed') return '<small title="Not recorded on its own: the run total also holds the unfinished iteration">—</small>';
    const rest = typeof total === 'number' ? total - spent : null;
    const parts = exp.benchmark || exp.holdout ? 'baseline and benchmark' : 'baseline';
    return rest !== null && rest > 0.00005
      ? `<b title="The run's total less its iterations">${a.fmtUsd(rest)}</b><small>${parts}</small>`
      : '<small>—</small>';
  }

  function lanesHtml(a, exp, cycles, selectedK) {
    const labels = LANES.map(([key, name, hint]) => `<span class="audit-cell audit-cell--${key}"><b>${name}</b><small>${hint}</small></span>`).join('');
    return `<div class="audit-lanes" style="--audit-cols:${cycles.length}">
        <div class="audit-labels" aria-hidden="true">
          <span class="audit-col-head"></span>
          <span class="audit-col-chart"><b>F1 score</b><small>validation set</small><i class="audit-axis-hi"></i><i class="audit-axis-lo"></i></span>
          ${labels}
        </div>
        <div class="audit-track" role="group" aria-label="Iterations of run ${a.esc(exp.run_number ?? '')}. Pick one to read its trail.">
          <svg class="audit-chart" aria-hidden="true" focusable="false"></svg>
          ${cycles.map((c, i) => columnHtml(a, exp, cycles, c, i, selectedK)).join('')}
        </div>
      </div>`;
  }

  // The line chart sits over the chart row of the columns, one point per column centre.
  function drawChart() {
    const track = host.querySelector('.audit-track');
    const svg = track?.querySelector('.audit-chart');
    const a = api();
    const exp = a?.run();
    if (!track || !svg || !exp) return;
    const cycles = closed(exp);
    const cols = [...track.querySelectorAll('.audit-col')];
    const band = cols[0]?.querySelector('.audit-col-chart');
    if (!cols.length || !band) return;
    const width = track.scrollWidth;
    const top = band.offsetTop;
    const height = band.offsetHeight;
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(top + height));
    svg.setAttribute('viewBox', `0 0 ${width} ${top + height}`);

    const points = cycles.map((c, i) => {
      const col = cols[i];
      return { c, x: col.offsetLeft + col.offsetWidth / 2, y: inForce(c), cand: c.k > 0 && c.status !== 'accepted' ? candidate(c) : null, n: c.metrics?.test_candidate?.system?.n };
    });
    const values = points.flatMap((p) => [p.y, p.cand]).filter((v) => v !== null);
    if (!values.length) { svg.innerHTML = ''; return; }
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (hi - lo < 0.02) { const mid = (hi + lo) / 2; lo = mid - 0.01; hi = mid + 0.01; }
    const pad = (hi - lo) * 0.18;
    lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
    const y = (v) => top + 26 + (1 - (v - lo) / (hi - lo || 1)) * (height - 40);
    const f = (n) => Math.round(n * 10) / 10;
    const pct = (v) => `${(v * 100).toFixed(1)}%`;
    const labels = host.querySelector('.audit-labels .audit-col-chart');
    if (labels) {
      labels.querySelector('.audit-axis-hi').textContent = pct(hi);
      labels.querySelector('.audit-axis-lo').textContent = pct(lo);
      labels.querySelector('.audit-axis-hi').style.top = `${f(y(hi) - top - 5)}px`;
      labels.querySelector('.audit-axis-lo').style.top = `${f(y(lo) - top - 5)}px`;
    }
    const known = points.filter((p) => p.y !== null);
    const path = known.map((p, i) => `${i ? 'L' : 'M'}${f(p.x)},${f(y(p.y))}`).join('');
    const area = known.length > 1
      ? `${path}L${f(known[known.length - 1].x)},${f(top + height - 4)}L${f(known[0].x)},${f(top + height - 4)}Z` : '';
    const grid = [hi, lo].map((v) => `<line class="audit-grid" x1="0" x2="${width}" y1="${f(y(v))}" y2="${f(y(v))}"/>`).join('');
    const labelAll = points.length <= 8;
    const selectedK = a.selectedK();
    // Above the point, below it when a candidate's leader goes up, beside it when below would leave the band.
    const label = (p, below) => {
      const under = y(p.y) + 19;
      const side = below && under > top + height - 2;
      return `<text class="audit-val" x="${f(side ? p.x + 9 : p.x)}" y="${f(side ? y(p.y) + 4 : below ? under : y(p.y) - 11)}" text-anchor="${side ? 'start' : 'middle'}">${pct(p.y)}</text>`;
    };
    const marks = points.map((p, i) => {
      if (p.y === null) return '';
      const base = p.c.k === 0;
      const kept = p.c.status === 'accepted';
      const show = labelAll || i === 0 || i === points.length - 1 || p.c.k === selectedK;
      const tried = p.cand !== null
        ? `<line class="audit-leader" x1="${f(p.x)}" x2="${f(p.x)}" y1="${f(y(p.y))}" y2="${f(y(p.cand))}"/><circle class="audit-pt is-tried" cx="${f(p.x)}" cy="${f(y(p.cand))}" r="4.5"><title>Candidate scored ${pct(p.cand)}${typeof p.n === 'number' ? ` on the ${p.n} images its panel decided` : ''}, not kept. The gate compares only the images both versions decided.</title></circle>` : '';
      // With a candidate above the point, its leader goes up, so the value sits below the point.
      const below = p.cand !== null && p.cand > p.y;
      return `${tried}<circle class="audit-pt ${base ? 'is-base' : kept ? 'is-kept' : 'is-held'}${p.c.k === selectedK ? ' is-selected' : ''}" cx="${f(p.x)}" cy="${f(y(p.y))}" r="${p.c.k === selectedK ? 6 : 5}"/>`
        + (show ? label(p, below) : '');
    }).join('');
    svg.innerHTML = `<defs><linearGradient id="auditFill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="currentColor" stop-opacity=".16"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>`
      + `${grid}${area ? `<path class="audit-area" d="${area}"/>` : ''}<path class="audit-line" d="${path}"/>${marks}`;
  }

  async function fillSizes(a, token) {
    const exp = a.run();
    const area = exp?.area || a.area();
    const cells = [...host.querySelectorAll('[data-audit-size]')];
    const versions = [...new Set(cells.map((el) => el.dataset.version).filter(Boolean))].slice(0, 24);
    const sizes = new Map(await Promise.all(versions.map(async (v) => [v, await versionSize(area, v)])));
    if (token !== state.token) return;
    drawTrade();
    cells.forEach((el) => {
      const size = sizes.get(el.dataset.version);
      if (el.dataset.auditSize === 'tokens') {
        el.textContent = size?.tokens ? tokensShort(size.tokens) : '—';
        if (size?.tokens) el.title = `About ${size.tokens.toLocaleString('en-US')} tokens in the question and ${a.policyParts?.(el.dataset.version).pairs ? 'all that was added to it' : 'all its rules'}`;
      } else if (el.dataset.auditSize === 'delta') {
        const prev = el.dataset.prev ? sizes.get(el.dataset.prev) : null;
        const diff = prev?.tokens && size?.tokens ? size.tokens - prev.tokens : 0;
        el.textContent = diff ? `${diff > 0 ? '+' : MINUS}${tokensShort(Math.abs(diff))}` : '';
        el.className = diff > 0 ? 'is-up' : diff < 0 ? 'is-down' : '';
      }
    });
  }

  // ---- recall against false positives ---------------------------------------------------
  // Recall goes up and the false positive rate goes right, so the top left is best. Bigger, with
  // cleaner arrows and an interactive summary of what led to each change. One point per policy in
  // force (the start, then each kept edit), plus hollow points for dropped candidates.
  // The dashed path follows time. Arrows show comparisons to the parent. The panel beside the
  // plot tells the picked (or hovered) cycle's story: what moved, what the edit changed, and why the
  // gate decided. Around the step the picked cycle started from, a shaded area shows where the gate
  // could keep a candidate: its own slack where the run recorded one, otherwise a what-if tolerance.

  const ruleName = (id) => state.titles.get(id) || String(id || '').replace(/^[A-Z]+\./, '').replace(/\./g, ' › ').replace(/_/g, ' ');
  // What a cycle learned: the run's own list since 2026-12-20, else the files it changed.
  function learned(c) {
    if (Array.isArray(c.learned) && c.learned.length) {
      return c.learned.filter((row) => row && (row.kind === 'node' || row.node_id))
        .map((row) => ({ id: row.node_id, change: row.change, title: titled(row.title) || ruleName(row.node_id) }));
    }
    return (c.edit_summary || []).map((e) => {
      const id = String(e.path || '').replace(/\.md$/, '');
      return { id, change: e.change, title: ruleName(id) };
    });
  }
  const CHANGE_MARK = { added: '+', modified: '~', removed: MINUS };

  // ---- the key rule of a step: its own words, from the policy files -------------
  // Show the key rule beside the plot. The run records which guidelines changed; their text
  // comes from the full render of the version, one section per file ("<!-- id.md -->").
  function policyNodes(area, version) {
    const key = `${area}/${version}`;
    if (!state.texts) state.texts = new Map();
    if (state.texts.has(key)) return state.texts.get(key);
    const q = `area=${encodeURIComponent(area)}&version=${encodeURIComponent(version)}`;
    const bust = (url) => (window.cacheBust ? window.cacheBust(url) : url);
    const promise = fetch(bust(`/api/policy/render?${q}&render=full`)).then((r) => (r.ok ? r.text() : '')).catch(() => '').then((text) => {
      const nodes = new Map();
      const parts = String(text).split(/<!--\s*(\S+?)\.md\s*-->/);
      for (let i = 1; i < parts.length; i += 2) {
        nodes.set(parts[i].split('/').pop(), String(parts[i + 1] || '').replace(/^\s*---\n[\s\S]*?\n---\s*\n/, '').trim());
      }
      if (!nodes.size) state.texts.delete(key); // try again next time
      return nodes;
    });
    state.texts.set(key, promise);
    return promise;
  }
  // A few lines that say the rule: for a new guideline its decisive test (else its first criteria);
  // for an edited one the lines it gained.
  function ruleExcerpt(body, before) {
    const lines = (t) => String(t || '').split('\n').map((l) => l.trim()).filter(Boolean);
    const isHead = (l) => /^#/.test(l);
    const clean = (l) => {
      const t = l.replace(/^[-*]\s+/, '').replace(/^\d+\.\s+/, '').replace(/\*\*|__|`/g, '').trim();
      return t.length > 220 ? `${t.slice(0, 219)}…` : t;
    };
    if (typeof before === 'string') {
      const old = new Set(lines(before));
      const fresh = lines(body).filter((l) => !isHead(l) && !old.has(l));
      return { kind: 'gained', lines: fresh.slice(0, 3).map(clean), more: Math.max(0, fresh.length - 3) };
    }
    const all = lines(body);
    const section = (re) => {
      const i = all.findIndex((l) => /^##/.test(l) && re.test(l));
      if (i < 0) return null;
      const out = [];
      for (let j = i + 1; j < all.length && !isHead(all[j]); j += 1) out.push(all[j]);
      return out.length ? { name: all[i].replace(/^#+\s*/, ''), out } : null;
    };
    const pick = section(/decisive/i) || section(/positive criteria|decide|use this/i) || { name: '', out: all.filter((l) => !isHead(l)) };
    return { kind: 'new', section: pick.name, lines: pick.out.slice(0, 3).map(clean), more: Math.max(0, pick.out.length - 3) };
  }
  // The change most likely to carry a step: a new guideline first, then an edited one.
  const keyRuleOf = (rules) => [...rules].sort((x, y) => ({ added: 0, modified: 1 }[x.change] ?? 2) - ({ added: 0, modified: 1 }[y.change] ?? 2))[0] || null;
  async function fillKeyRule(box, exp) {
    const el = box.querySelector('.audit-story-key[data-key-after]');
    if (!el) return;
    const area = exp.area || '';
    const id = el.dataset.keyId;
    const [after, before] = await Promise.all([
      policyNodes(area, el.dataset.keyAfter),
      el.dataset.keyBefore ? policyNodes(area, el.dataset.keyBefore) : Promise.resolve(new Map())
    ]);
    if (!el.isConnected) return;
    const quote = el.querySelector('.audit-story-quote');
    const body = after.get(id);
    if (!quote) return;
    if (!body) { quote.remove(); return; }
    const ex = ruleExcerpt(body, el.dataset.keyChange === 'modified' && before.has(id) ? before.get(id) : null);
    const esc = api()?.esc || ((t) => String(t));
    if (!ex.lines.length) { quote.innerHTML = '<p class="audit-story-small">Only its settings changed, not its wording.</p>'; return; }
    const lead = ex.kind === 'gained' ? 'What it now says' : ex.section ? ex.section : 'What it says';
    quote.innerHTML = `<small>${esc(lead)}</small><ul>${ex.lines.map((l) => `<li>${esc(window.rushStudyFormat?.inWords(l) ?? l)}</li>`).join('')}</ul>${ex.more ? `<small>and ${plural(ex.more, 'more line')}</small>` : ''}`;
  }
  function axisControls() {
    const fields = (id, name) => {
      const input = (side, label) => `<label><span>${side === 'min' ? 'Min' : 'Max'} %</span>
        <input type="text" inputmode="decimal" autocomplete="off" maxlength="14"
        data-limit="${id}-${side}" aria-label="${name} ${label} in percent" placeholder="Auto"></label>`;
      return `<div class="audit-range-row"><b>${name}</b>
        ${input('min', 'minimum')}${input('max', 'maximum')}
        <button type="button" data-axis-auto="${id}" aria-label="Auto scale ${name}">Auto</button></div>`;
    };
    return `<div class="audit-scale">
      <details class="audit-ranges">
        <summary>Axis ranges <span data-scale-mode>Auto</span></summary>
        <div class="audit-range-row audit-range-head" aria-hidden="true"><span></span><span>Min %</span><span>Max %</span></div>
        ${fields('x', 'FPR')}${fields('y', 'Recall')}
        <div class="audit-range-buttons">
          <button type="button" data-scale-full>Show 0–100%</button>
          <button type="button" data-scale-apply>Apply ranges</button>
        </div>
        <p data-scale-error role="alert" hidden></p>
      </details>
      <button type="button" data-scale-reset aria-label="Reset both axes to automatic ranges">Reset</button>
      <p data-scale-note role="status" hidden></p>
    </div>`;
  }

  function syncAxes(ctx, exp, xa, ya, outside, constants) {
    const controls = ctx.root.querySelector('.audit-scale');
    const st = ctx.st;
    const ranges = st.ranges;
    const field = (axis, side) => controls.querySelector(`[data-limit="${axis}-${side}"]`);
    const error = controls.querySelector('[data-scale-error]');
    const details = controls.querySelector('details');
    const selector = `${exp.experiment_id}/${st.tradeWho}`;
    const fresh = controls.dataset.series !== selector;
    if (fresh) {
      controls.dataset.series = selector;
      details.open = !!st.axesOpen;
      details.ontoggle = () => { st.axesOpen = details.open; };
    }
    function setFields(id) {
      for (const side of ['min', 'max']) {
        const value = ranges[id]?.[side];
        field(id, side).value = value == null ? '' : RushRateAxes.percent(value);
      }
    }
    for (const [id, axis] of [['x', xa], ['y', ya]]) {
      if (fresh) setFields(id);
      for (const side of ['min', 'max']) {
        field(id, side).placeholder = RushRateAxes.percent(axis[side]);
      }
    }
    if (fresh) error.hidden = true;
    controls.querySelector('[data-scale-mode]').textContent = ranges.x || ranges.y
      ? ranges.x && ranges.y ? 'Manual' : ranges.x ? 'Manual FPR' : 'Manual recall' : 'Auto';
    const note = controls.querySelector('[data-scale-note]');
    note.textContent = outside ? `${plural(outside, 'point')} outside the displayed range. Reset to see all points.` : constants;
    note.hidden = !note.textContent;
    // Update the controls in place so a redraw cannot interrupt numeric input.
    const apply = () => {
      const next = {};
      for (const id of ['x', 'y']) {
        try {
          next[id] = RushRateAxes.parse(field(id, 'min').value, field(id, 'max').value);
        } catch (err) {
          error.textContent = (id === 'x' ? 'FPR. ' : 'Recall. ') + err.message;
          error.hidden = false;
          return;
        }
      }
      Object.assign(ranges, next);
      error.hidden = true;
      drawTrade(ctx);
    };
    controls.onkeydown = e => {
      if (e.key === 'Enter' && e.target.matches('[data-limit]')) { e.preventDefault(); apply(); }
    };
    controls.onclick = e => {
      const button = e.target.closest('button');
      if (!button) return;
      if (button.hasAttribute('data-scale-apply')) { apply(); return; }
      const id = button.dataset.axisAuto;
      for (const key of id ? [id] : ['x', 'y']) {
        ranges[key] = button.hasAttribute('data-scale-full') ? { min: 0, max: 1 } : null;
        setFields(key);
      }
      error.hidden = true;
      drawTrade(ctx);
    };
  }

  function tradeHtml(a, exp, cycles, ctx = MAIN) {
    const { esc } = a;
    const st = ctx.st;
    const cls = positiveClass(exp);
    const rg = runRateGate(exp);
    const onlyStart = !cycles.some((c) => c.k > 0);
    const scorers = a.runScorers(cycles).filter((sc) => cycles.some((c) => rates(c.metrics?.test?.[sc], cls).recall !== null));
    if (!scorers.length) return '';
    if (!scorers.includes(st.tradeWho)) st.tradeWho = scorers.includes('system') ? 'system' : scorers[0];
    const ordered = [...scorers.filter((sc) => sc === 'system'), ...scorers.filter((sc) => sc !== 'system')];
    const who = ordered.map((sc) => `<button type="button" class="audit-seg" data-trade-who="${esc(sc)}" aria-pressed="${sc === st.tradeWho}">${esc(sc === 'system' ? 'Panel' : a.seriesName(sc))}</button>`).join('');
    const tol = onlyStart ? '' : rg
      ? `<span class="audit-trade-tol" title="The tolerance this run's gate used">Gate tolerance: ${esc(tolLabel(rg))}</span>`
      : `<label class="audit-trade-tol">What-if tolerance <select data-trade-tol>${[0, 0.01, 0.02, 0.03, 0.05].map((t) => `<option value="${t}"${t === st.tradeTol ? ' selected' : ''}>${t ? `${+(t * 100).toFixed(0)} point${t === 0.01 ? '' : 's'}` : 'none'}</option>`).join('')}</select></label>`;
    const what = cls ? `recall, the share of ${classItems(cls)} it caught` : 'recall, averaged over the classes (macro recall)';
    const note = onlyStart ? 'This run read its starting policy and tried no edits, so its gate had nothing to decide.'
      : rg && !gateTrade(a, exp, cycles) ? 'No draft reached the gate, so only the start is plotted.'
      : rg ? `The panel's points are the gate's own numbers before and after each step${gateBasis(rg) === 'all' ? ', on every validation image (an undecided one counts as not flagged)' : ', on the images both versions decided'}. A judge's view uses that judge's own validation scores.`
      : `This run's gate ${exp.gate_mode === 'agent_only' ? 'was its agent alone' : exp.gate_mode === 'off' ? 'was off' : 'decided on macro F1'}, so the shaded area is a what-if: where a recall and false positive gate with the tolerance above would have let a candidate through. It is a view, not the run's decision.`;
    return `<section class="audit-trade" aria-labelledby="${ctx.idp}TradeTitle">
        <div class="audit-trade-head">
          <div>
            <h4 id="${ctx.idp}TradeTitle">Recall against false positives</h4>
            <p>The vertical axis shows ${esc(what)}. The horizontal axis shows the false positive rate (FPR). The top left is best.${onlyStart ? '' : ' Tap a point to see what changed.'}</p>
          </div>
          <div class="audit-trade-controls">
            ${ctx.source && ordered.length === 1 ? '' : `<div class="audit-segs" role="group" aria-label="Whose rates to plot">${who}</div>`}
            ${tol}
          </div>
        </div>
        <div class="audit-trade-body">
          <div class="audit-trade-plot">
            ${axisControls()}
            <svg class="audit-trade-svg" role="group" aria-label="Recall against false positive rate for each iteration"></svg>
            <div class="audit-gains" role="group" aria-label="Largest improvements on validation" hidden></div>
          </div>
          <aside class="audit-story" aria-live="polite" aria-label="What led to the picked iteration"></aside>
        </div>
        <details class="audit-more"><summary>How to read this plot</summary>
          <p class="audit-trade-key"></p>
          <p class="audit-trade-note">${esc(note)} <span class="audit-trade-missing"></span></p>
        </details>
        ${exp.area === 'MNIST_Digits' && !ctx.source ? '<section class="digit-matrix" aria-label="Digit confusions on validation images"></section>' : ''}
      </section>`;
  }

  // A run gated on recall and FPR records the panel's rates before and after each step as the gate
  // measured them (with its own judges and images). The panel's points use those, so a point and its
  // gate step always agree; where the gate measured the policy in force differently from the point
  // before (a judge left out of the vote, another set of images), the step is "rebased".
  // Why the gate's "before" moved without a kept edit, from the record: a judge left the vote, the
  // gate asked again about the images this edit changed (gate_reask, a majority of readings), or it
  // compared another set of images (older "common" basis: the images both versions decided).
  function rebaseWhy(a, exp, p) {
    const panel = a.panelLeftOut ? a.panelLeftOut(exp) : null;
    const prevK = p.prev?.measuredAt ?? p.prev?.c?.k;
    const why = [];
    if (panel && typeof prevK === 'number' && !panel.same(prevK, p.c.k)) {
      const left = panel.at(p.c.k).filter((m) => !panel.at(prevK).includes(m));
      if (left.length) why.push(`${(a.modelName ? left.map(a.modelName) : left).join(' and ')} had left the panel's vote`);
    }
    const reask = p.c?.gate_reask;
    if (reask && Array.isArray(reask.ids) && reask.ids.length) {
      why.push(`the gate asked the judges again about the ${reask.ids.length} images this edit changed and ${reask.counts === 'sum' ? 'counted all readings' : 'took the majority answer'}, for both versions`);
    }
    const nNow = p.c?.gate?.comparison?.n_common;
    const nBefore = p.prev?.n;
    if (typeof nNow === 'number' && typeof nBefore === 'number' && nNow !== nBefore) why.push(`it compared other images (${nNow}, not ${nBefore})`);
    return why.length ? why.join('; ') : 'its reading of the same images changed';
  }

  function gateTrade(a, exp, cycles) {
    if (!runRateGate(exp)) return null;
    const num = (v) => typeof v === 'number' && Number.isFinite(v);
    const base = cycles.find((c) => c.k === 0) || { k: 0, metrics: {} };
    const steps = [];
    const tries = [];
    let cur = null;
    cycles.forEach((c) => {
      if (c.k === 0) return;
      const g = rateGate(c.gate);
      if (!g || !num(g.recall_before) || !num(g.fpr_before)) { tries.push({ c, recall: null, fpr: null, from: cur }); return; }
      const n = g.comparison?.n_common ?? null;
      if (!cur) { cur = { c: base, recall: g.recall_before, fpr: g.fpr_before, n, version: a.versionInForceAfter(0), gate: true, basis: gateBasis(g) }; steps.push(cur); }
      const moved = Math.abs(g.recall_before - cur.recall) > 1e-12 || Math.abs(g.fpr_before - cur.fpr) > 1e-12;
      const from = moved ? { c: cur.c, recall: g.recall_before, fpr: g.fpr_before, version: cur.version, rebased: true } : cur;
      const after = num(g.recall_after) && num(g.fpr_after) ? { recall: g.recall_after, fpr: g.fpr_after } : { recall: null, fpr: null };
      const point = { c, ...after, n, from, prev: cur, gate: true, basis: gateBasis(g) };
      if (c.status === 'accepted' && after.recall !== null) {
        point.version = a.versionInForceAfter(c.k);
        steps.push(point);
        cur = point;
      } else {
        tries.push(point);
        // The latest measurement of the policy in force is the rebased one.
        if (moved) cur = { ...cur, recall: g.recall_before, fpr: g.fpr_before, measuredAt: c.k, n };
      }
    });
    return steps.length ? { steps, tries, end: cur } : null;
  }
  // The head's start and end, as the gate measured the policy in force.
  function gateMeasured(exp) {
    const a = api();
    if (!a) return null;
    const t = gateTrade(a, exp, closed(exp));
    return t ? { start: t.steps[0], end: t.end } : null;
  }

  function tradeData(a, exp, cycles, who = state.tradeWho) {
    const cls = positiveClass(exp);
    if (who === 'system') {
      const g = gateTrade(a, exp, cycles);
      if (g) return { steps: g.steps, tries: g.tries, cls };
    }
    const steps = [];
    const tries = [];
    let prev = null;
    cycles.forEach((c) => {
      const scores = c.metrics?.test?.[who];
      const inForce = rates(scores, cls);
      // A missing positive class falls back to macro on older plots. Don't
      // compare that fallback or a partial set against a full class reading.
      if (scores?.n_abstained > 0 || (cls && !scores?.per_class?.[cls])) inForce.incomplete = true;
      if (c.k === 0 || !prev) {
        if (inForce.recall !== null && inForce.fpr !== null) { prev = { c, ...inForce, version: a.versionInForceAfter(c.k) }; steps.push(prev); }
        return;
      }
      const cand = rates(c.metrics?.test_candidate?.[who], cls);
      if (c.status === 'accepted' && inForce.recall !== null && inForce.fpr !== null) {
        const step = { c, ...inForce, from: prev, version: a.versionInForceAfter(c.k) };
        steps.push(step);
        prev = step;
      } else if (cand.recall !== null && cand.fpr !== null) {
        tries.push({ c, ...cand, from: prev });
      } else {
        tries.push({ c, recall: null, fpr: null, from: prev });
      }
    });
    return { steps, tries, cls };
  }

  // Rank only kept parent/child pairs. A gate can remeasure the parent on this
  // step's images, so p.from (not the previous plotted point) is the reference.
  // Raw judge scores need complete coverage of the same fixed validation set.
  // An edit that improved one rate and left the other alone comes first. When there is none, the
  // kept edits that gave up a little of one rate for the other are shown with both numbers.
  function largestGains(exp, cycles, steps) {
    const parents = new Map();
    let parentK = 0;
    for (const c of cycles) {
      if (c.k === 0 || c.status !== 'accepted') continue;
      parents.set(c.k, parentK);
      parentK = c.k;
    }
    const n = exp.splits?.test_ids?.length ?? exp.test_n;
    const eps = 1e-12;
    const pairs = [];
    for (const p of steps) {
      const { c, from } = p;
      if (!from || !parents.has(c.k) || parents.get(c.k) !== from.c.k) continue;
      const before = versionOf(c.generator_before) || c.generator_before;
      if (before && before !== from.version) continue;
      if ((p.n != null && !(p.n > 0)) || ![from.fpr, p.fpr, from.recall, p.recall].every(v => Number.isFinite(v) && v >= 0 && v <= 1)) continue;
      if (!p.gate && (p.incomplete || from.incomplete || exp.test_mode === 'resample' || c.test_ids || from.c.test_ids ||
          !(p.n > 0) || p.n !== from.n || (n != null && p.n !== n))) continue;
      const recall = p.recall - from.recall;
      const fpr = from.fpr - p.fpr;
      if (recall > eps || fpr > eps) pairs.push({ p, recall, fpr });
    }
    const clean = pairs.filter(row => row.recall >= -eps && row.fpr >= -eps);
    if (clean.length) pairs.splice(0, pairs.length, ...clean);
    // The stored rates are rounded to six decimals, so more digits than these would be noise.
    const size = v => Number((Math.abs(v) * 100).toPrecision(3));
    const gains = new Map();
    for (const metric of ['recall', 'fpr']) {
      const best = Math.max(0, ...pairs.map(row => row[metric]));
      if (best <= eps) continue;
      for (const row of pairs) {
        if (row[metric] <= eps || best - row[metric] > eps) continue;
        const k = row.p.c.k;
        if (!gains.has(k)) gains.set(k, { p: row.p, labels: [] });
        const points = size(row[metric]);
        gains.get(k).labels.push(metric === 'recall' ? `Largest recall gain +${points} pp` : `Largest FPR drop −${points} pp`);
        if (row.recall < -eps) gains.get(k).cost = `Recall −${size(row.recall)} pp`;
        if (row.fpr < -eps) gains.get(k).cost = `FPR +${size(row.fpr)} pp`;
      }
    }
    return gains;
  }

  function stepRules(c, cycles) {
    const stackKs = Array.isArray(c.stack_gate?.cycles) && c.stack_gate.cycles.length > 1 ? c.stack_gate.cycles.map(Number) : null;
    const members = stackKs ? stackKs.map((sk) => cycles.find((x) => x.k === sk)).filter(Boolean) : [c];
    const rules = c.k > 0 ? members.flatMap((mc) => learned(mc).map((r) => ({ ...r, k: mc.k }))) : [];
    const byId = new Map();
    rules.forEach((r) => {
      const at = byId.get(r.id);
      if (at) { at.ks.push(r.k); if (r.change === 'added') at.change = 'added'; } else byId.set(r.id, { ...r, ks: [r.k] });
    });
    const groups = [...byId.values()];
    const summary = !stackKs && groups.length <= 1 && typeof c.rule_focus?.summary === 'string' ? c.rule_focus.summary.trim() : '';
    return { stackKs, groups, summary };
  }

  function gainsHtml(a, cycles, gains, selectedK, { thing, whole } = MAIN) {
    if (!gains.size) return cycles.some(c => c.k > 0 && c.status === 'accepted')
      ? `<p>No kept ${thing} with comparable readings improved recall or FPR on validation.</p>` : '';
    const buttons = [...gains.values()].map(({ p, labels, cost }) => {
      const { c } = p;
      const { stackKs, groups, summary } = stepRules(c, cycles);
      const title = stackKs ? `Shared result for iterations ${stackKs.join(', ')}`
        : groups.length > 1 ? `Shared result for ${a.pairsAdded?.(c) || `${groups.length} guidelines`}`
          : titled(summary) || groups[0]?.title || `View the ${thing}`;
      return `<button type="button" data-story-step="${c.k}" aria-pressed="${c.k === selectedK}">
        <span>Iteration ${c.k} · ${a.esc(a.policyName(p.from.version))} → ${a.esc(a.policyName(p.version))}</span>
        ${labels.map(label => `<b>${a.esc(label)}</b>`).join('')}
        ${cost ? `<span>${a.esc(cost)}</span>` : ''}
        <span>${a.esc(title)}</span></button>`;
    }).join('');
    const traded = [...gains.values()].some(({ cost }) => cost);
    return `<p>These kept ${thing}s improved one validation rate ${traded ? 'at some cost to the other, as shown.'
      : 'without worsening the other.'} Changes are in percentage points (pp) from the previous ${whole}. Select ${thing === 'edit' ? 'an edit' : `a ${thing}`} to see its evidence.</p>${buttons}`;
  }

  // The images behind the kept changes (change-images.js), with what each change did to the two rates.
  function imagesHtml(a, exp, cycles, selectedK) {
    const cls = positiveClass(exp);
    let last = cycles[0];
    const kept = cycles.filter((c) => c.k > 0 && c.status === 'accepted').map((c) => {
      const before = rates(last.metrics?.test?.system, cls), after = rates(c.metrics?.test?.system, cls), { stackKs, groups } = stepRules(c, cycles);
      const right = { before: last.metrics?.test?.system?.accuracy ?? null, after: c.metrics?.test?.system?.accuracy ?? null };
      last = c;
      const fact = (name, from, to) => (from !== null && to !== null
        ? `<span><i>${name}</i> ${from === to ? `still ${a.fmtPct(to, rateDigits(to))}` : a.flowHtml(a.fmtPct(from, rateDigits(from, to)), a.fmtPct(to, rateDigits(from, to)))}</span>` : '');
      return { c, parts: stackKs ? cycles.filter((part) => stackKs.includes(part.k)) : [c], rules: groups,
        facts: cls ? fact('Recall', before.recall, after.recall) + fact('False positives', before.fpr, after.fpr) : fact('Right answers', right.before, right.after) };
    });
    return window.rushChangeImages.block({ exp, kept, chip: a.changeChip, selectedK });
  }

  // The band's half-widths for the picked cycle: the gate's recorded slack, else the what-if tolerance.
  function slackFor(c, from, ctx = MAIN) {
    const rule = rateGate(c?.gate)?.rule;
    if (rule && typeof rule.recall_slack === 'number' && typeof rule.fpr_slack === 'number') {
      return { recall: rule.recall_slack, fpr: rule.fpr_slack, recorded: true };
    }
    if (ctx.st.tradeWho !== 'system' || !from || runRateGate(apiOf(ctx).run())) return null;
    const t = ctx.st.tradeTol;
    if (!t) return null;
    const unit = imageUnits(from.c?.metrics?.test?.system, positiveClass(apiOf(ctx)?.run()));
    return { recall: Math.max(t, unit.recall), fpr: Math.max(t, unit.fpr), recorded: false };
  }
  // One image's worth of each rate on a scored set, as the gate's image floor works it out.
  function imageUnits(scores, cls) {
    const pc = scores?.per_class || {};
    const counts = Object.fromEntries(Object.entries(pc).map(([k, v]) => [k, Number(v?.support) || 0]).filter(([, v]) => v > 0));
    const names = Object.keys(counts);
    const n = names.reduce((sum, k) => sum + counts[k], 0);
    if (!names.length || !n) return { recall: 0, fpr: 0 };
    if (cls && counts[cls]) {
      const neg = n - counts[cls];
      return { recall: 1 / counts[cls], fpr: neg > 0 ? 1 / neg : 0 };
    }
    const k = names.length;
    const others = names.map((c) => n - counts[c]).filter((o) => o > 0);
    return {
      recall: names.reduce((sum, c) => sum + 1 / counts[c], 0) / k / k,
      fpr: others.length ? others.reduce((sum, o) => sum + 1 / o, 0) / others.length / k : 0
    };
  }

  function drawTrade(ctx = MAIN) {
    const a = apiOf(ctx);
    const exp = a?.run();
    const svg = ctx.root.querySelector('.audit-trade-svg');
    if (!a || !exp || !svg) return;
    const cycles = closed(exp);
    const { steps, tries } = tradeData(a, exp, cycles, ctx.st.tradeWho);
    const width = svg.clientWidth || svg.parentElement.clientWidth;
    const group = ctx.root.querySelector('.audit-gains');
    if (!width || !steps.length) {
      svg.innerHTML = '';
      if (group) group.hidden = true;
      renderStory(ctx);
      return;
    }
    const narrow = width < 560;
    // Bigger than before: about two thirds as tall as it is wide.
    const height = Math.round(narrow ? Math.max(300, Math.min(420, width * 0.95)) : Math.max(360, Math.min(620, width * 0.72)));
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('height', String(height));
    const selectedK = a.selectedK() ?? cycles[cycles.length - 1].k;
    const gains = largestGains(exp, cycles, steps);
    if (group) {
      const focusK = group.contains(document.activeElement) ? document.activeElement.dataset.storyStep : ctx.st.focusGain;
      const markup = gainsHtml(a, cycles, gains, selectedK, ctx);
      group.hidden = !markup;
      group.innerHTML = markup;
      if (focusK != null) group.querySelector(`[data-story-step="${Number(focusK)}"]`)?.focus({ preventScroll: true });
      ctx.st.focusGain = null;
    }
    RushDigitMatrix.render(ctx.root.querySelector('.digit-matrix'), a, exp, cycles, selectedK, ctx.st.tradeWho);
    const picked = cycles.find((c) => c.k === selectedK);
    const pickedPoint = picked ? [...steps, ...tries].find((p) => p.c.k === picked.k && p.from) : null;
    const pickedFrom = picked && picked.k > 0
      ? pickedPoint?.from || [...steps].reverse().find((s0) => s0.c.k < picked.k) || steps[0] : null;
    const slack = picked && pickedFrom ? slackFor(picked, pickedFrom, ctx) : null;
    const known = [...steps, ...tries.filter((t) => t.recall !== null)];
    // Use every measured point, including a re-read of an incumbent. Gate slack
    // is a shaded overlay, never a measurement that widens the data range.
    const observations = known.concat(known.map(p => p.from).filter(Boolean));
    const fprs = observations.map(p => p.fpr);
    const recalls = observations.map(p => p.recall);
    const st = ctx.st;
    const series = `${exp.experiment_id}/${st.tradeWho}`;
    if (st.rangeSeries !== series) {
      st.rangeSeries = series;
      st.ranges = {};
    }
    const ya = RushRateAxes.scale(recalls, st.ranges.y, narrow ? 5 : 6);
    const labelWidth = axis => Math.max(...axis.labels.map(v => v.length)) * 8;
    const m = { l: Math.max(54, 44 + labelWidth(ya)), t: 20, b: 58 };
    let count = narrow ? 4 : 6;
    let xa;
    // Leave room for percent signs and fractional ticks even on narrow phones.
    for (; count > 0; count--) {
      xa = RushRateAxes.scale(fprs, st.ranges.x, count);
      m.r = Math.max(19, 3 + labelWidth(xa) / 2);
      if ((width - m.l - m.r) / (xa.ticks.length - 1) >= labelWidth(xa) + 6 || count === 1) break;
    }
    const stagger = width - m.l - m.r < labelWidth(xa) + 6;
    if (stagger) m.b += 16;
    const left = m.l, right = width - m.r, top = m.t, bottom = height - m.b;
    const x = v => left + xa.fraction(v) * (right - left);
    const y = v => bottom - ya.fraction(v) * (bottom - top);
    const inside = p => xa.contains(p.fpr) && ya.contains(p.recall);
    const f = n => Math.round(n * 10) / 10;
    const pct = v => `${RushRateAxes.percent(v)}%`;
    const constant = (values, title) => known.length > 1 && values.every(v => Math.abs(v - values[0]) < 1e-12)
      ? `${title} stayed at ${pct(values[0])}.` : '';
    syncAxes(ctx, exp, xa, ya, known.filter(p => !inside(p)).length,
      [constant(fprs, 'FPR'), constant(recalls, 'Recall')].filter(Boolean).join(' '));
    const xTitle = width < 290 ? 'False positive rate' : 'False positive rate · lower is better';
    const yTitle = 'Recall · higher is better';
    const grid = xa.ticks.map((v, i) => `<line class="audit-tg${v === 0 ? ' is-zero' : ''}" x1="${f(x(v))}" x2="${f(x(v))}" y1="${top}" y2="${bottom}"/><text class="audit-tt" x="${f(x(v))}" y="${bottom + 31 + (stagger && i ? 16 : 0)}" text-anchor="middle">${xa.labels[i]}</text>`).join('')
      + ya.ticks.map((v, i) => `<line class="audit-tg${v === 0 ? ' is-zero' : ''}" x1="${left}" x2="${right}" y1="${f(y(v))}" y2="${f(y(v))}"/><text class="audit-tt" x="${left - 21}" y="${f(y(v) + 4)}" text-anchor="end">${ya.labels[i]}</text>`).join('')
      + `<text class="audit-ta" x="${f(width / 2)}" y="${height - 4}" text-anchor="middle">${xTitle}</text>`
      + `<text class="audit-ta" transform="translate(10 ${f((bottom + top) / 2)}) rotate(-90)" text-anchor="middle">${yTitle}</text>`;
    // One rate has to get better, and only then may the other slip by its tolerance. So the corner
    // where both are worse is cut out. Only the visible part of the rate plane is shaded.
    let band = '';
    if (slack && pickedFrom) {
      const seenX = v => Math.min(right, Math.max(left, x(v))), seenY = v => Math.min(bottom, Math.max(top, y(v)));
      const x0 = seenX(pickedFrom.fpr), x1 = seenX(pickedFrom.fpr + slack.fpr);
      const y0 = seenY(pickedFrom.recall), y1 = seenY(pickedFrom.recall - slack.recall);
      if ((x1 > left && y0 > top) || (x0 > left && y1 > top)) {
        band = `<path class="audit-band${slack.recorded ? ' is-recorded' : ''}" d="M${left},${top}H${f(x1)}V${f(y0)}H${f(x0)}V${f(y1)}H${left}Z"><title>${slack.recorded ? "The gate's room" : 'What-if tolerance'} for iteration ${picked.k}. One rate has to get better. Then recall may fall by ${pct(slack.recall)} or false positives may rise by ${pct(slack.fpr)}.</title></path>`;
      }
    }

    const R = { base: 8, kept: 11, try: 10 };
    const plotted = [...steps.map((p) => ({ p, kind: 'step', r: p.c.k === 0 ? R.base : R.kept })),
      ...tries.filter(t => t.recall !== null).map(p => ({ p, kind: 'try', r: R.try }))]
      .filter(item => inside(item.p));
    // Never move a measurement. If the numbered tags collide, only move the tag
    // and connect it to a dot at the actual reading. Arrows use the dot.
    const anchors = plotted.map(({ p }) => ({ px: x(p.fpr), py: y(p.recall) }));
    const placed = [];
    const pointers = [];
    plotted.forEach((item, index) => {
      const home = anchors[index];
      Object.assign(item, home);
      const clear = (pt, taken) => taken.every(o => Math.hypot(pt.px - o.px, pt.py - o.py) >= 25);
      if (!clear(home, placed)) {
        search: for (let distance = 29; distance < Math.hypot(width, height); distance += 26) {
          for (let k = 0; k < 12; k++) {
            const theta = k * Math.PI / 6;
            const pt = { px: home.px + distance * Math.cos(theta), py: home.py + distance * Math.sin(theta) };
            if (pt.px < left || pt.px > right || pt.py < top || pt.py > bottom) continue;
            if (!clear(pt, placed) || !clear(pt, anchors)) continue;
            Object.assign(item, pt);
            item.offset = true;
            pointers.push(`<line class="audit-leader" x1="${f(home.px)}" y1="${f(home.py)}" x2="${f(pt.px)}" y2="${f(pt.py)}"/><circle class="audit-reading" cx="${f(home.px)}" cy="${f(home.py)}" r="3"/>`);
            break search;
          }
        }
      }
      placed.push(item);
    });
    plotted.forEach((item) => {
      const gap = Math.min(...plotted.filter((o) => o !== item).map((o) => Math.hypot(o.px - item.px, o.py - item.py)), 40);
      item.hitR = Math.max(item.r + 2, Math.min(20, gap / 2));
    });
    const at = p => {
      const tag = plotted.find(item => item.p === p);
      return { px: x(p.fpr), py: y(p.recall), r: tag && !tag.offset ? tag.r : 3 };
    };
    // Arrows end at the edge of the point they reach, with a head; a short one keeps its head only.
    const arrow = (p0, p1, cls, head) => {
      const s0 = at(p0), s1 = at(p1);
      const dx = s1.px - s0.px, dy = s1.py - s0.py;
      const len = Math.hypot(dx, dy);
      const gap0 = s0.r + 2, gap1 = s1.r + 3;
      if (len <= gap0 + gap1 + 2) return '';
      const ux = dx / len, uy = dy / len;
      return `<path class="${cls}" d="M${f(s0.px + ux * gap0)},${f(s0.py + uy * gap0)}L${f(s1.px - ux * gap1)},${f(s1.py - uy * gap1)}" marker-end="url(#${head})"/>`;
    };
    const idp = String(ctx.idp || 'trade').replace(/[^A-Za-z0-9_-]/g, '');
    const defs = `<defs>
        <clipPath id="${idp}-plot"><rect x="${left}" y="${top}" width="${Math.max(0, right-left)}" height="${bottom-top}"/></clipPath>
        <marker id="${idp}-ah-kept" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path class="audit-ah is-kept" d="M0,0.8L9.5,5L0,9.2z"/></marker>
        <marker id="${idp}-ah-try" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path class="audit-ah is-try" d="M0,0.8L9.5,5L0,9.2z"/></marker>
      </defs>`;
    const rebased = [...steps, ...tries].filter((p) => p.from?.rebased && p.prev && p.recall !== null);
    const rebases = rebased.map((p) => {
      const s0 = at(p.prev);
      return `<path class="audit-rebase" d="M${f(s0.px)},${f(s0.py)}L${f(x(p.from.fpr))},${f(y(p.from.recall))}"/><circle class="audit-rebase-pt" cx="${f(x(p.from.fpr))}" cy="${f(y(p.from.recall))}" r="3.5"><title>The gate measured the policy in force here before iteration ${p.c.k}</title></circle>`;
    }).join('');
    // The chronological path includes rejected proposals. Their scores never
    // become the baseline for the gain calculation. Leave unscored gaps open.
    const ordered = [...known].sort((a, b) => a.c.k - b.c.k);
    const pairs = ordered.slice(1).map((p, i) => [ordered[i], p])
      .filter(([prev, p]) => p.c.k === prev.c.k + 1);
    const trail = pairs.map(([prev, p]) => {
      const a = at(prev), b = at(p);
      return `M${f(a.px)},${f(a.py)}L${f(b.px)},${f(b.py)}`;
    }).join('');
    const order = trail ? `<path class="audit-order" d="${trail}" aria-hidden="true"/>` : '';
    // When the parent and preceding point coincide the line already shows
    // their connection. Keep only the arrowhead over it.
    const arrowClass = (p, cls) => p.from.c.k === p.c.k - 1 && !p.from.rebased
      ? cls + ' audit-head-only' : cls;
    const legs = tries.filter((t) => t.recall !== null && t.from).map((t) => arrow(t.from, t, arrowClass(t, 'audit-try-leg'), `${idp}-ah-try`)).join('');
    const path = steps.slice(1).map((s1) => arrow(s1.from, s1, arrowClass(s1, 'audit-step-leg'), `${idp}-ah-kept`)).join('');
    const pointMarks = plotted.map(({ p, kind, px, py, r }) => {
      const k = p.c.k;
      const ring = k === selectedK ? `<circle class="audit-sel${kind === 'try' ? ' is-try' : ''}" cx="${f(px)}" cy="${f(py)}" r="${r + 5}"/>` : '';
      if (kind === 'step' && k === 0) return `${ring}<circle class="audit-step-pt is-base" cx="${f(px)}" cy="${f(py)}" r="${r}"/>`;
      const highlight = gains.has(k) ? `<circle class="audit-gain-ring" cx="${f(px)}" cy="${f(py)}" r="${r + 2}"/>` : '';
      const num = `<text class="audit-pt-num${kind === 'try' ? ' is-try' : ''}" x="${f(px)}" y="${f(py + 3.8)}" text-anchor="middle">${k}</text>`;
      return kind === 'step'
        ? `${ring}${highlight}<circle class="audit-step-pt is-kept" cx="${f(px)}" cy="${f(py)}" r="${r}"/>${num}`
        : `${ring}<circle class="audit-try-pt" cx="${f(px)}" cy="${f(py)}" r="${r}"/>${num}`;
    }).join('');
    const hits = plotted.map(({ p, kind, px, py, hitR, offset }) => {
      const k = p.c.k;
      const label = k === 0 ? 'Start' : `Iteration ${k}, ${kind === 'step' ? `kept, ${a.policyName(p.version)}` : 'not kept'}`;
      return `<circle class="audit-hit" cx="${f(px)}" cy="${f(py)}" r="${f(hitR)}" tabindex="0" role="button" data-trade-k="${k}" data-trade-kind="${kind}" aria-label="${a.esc(`${label}${gains.has(k) ? ', ' + gains.get(k).labels.join(', ') : ''}: recall ${pct(p.recall)}, false positive rate ${pct(p.fpr)}${offset ? ', label connected to the measured point' : ''}. Shows what led to it.`)}"/>`;
    }).join('');
    // Text only where it helps: the start's name and each kept version, placed off the points and arrows.
    const boxes = plotted.map((item) => ({ x: item.px - item.r - 2, y: item.py - item.r - 2, w: 2 * item.r + 4, h: 2 * item.r + 4 }));
    const lineBoxes = [];
    const reserveLine = (x0, y0, x1, y1) => {
      const n = Math.min(250, Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / 5)));
      for (let i = 0; i <= n; i += 1) lineBoxes.push({ x: x0 + (x1 - x0) * i / n - 2, y: y0 + (y1 - y0) * i / n - 2, w: 4, h: 4 });
    };
    pairs.forEach(([prev, p]) => {
      const a = at(prev), b = at(p);
      reserveLine(a.px, a.py, b.px, b.py);
    });
    [...steps.slice(1), ...tries.filter((t) => t.recall !== null && t.from)].forEach((p) => { const s0 = at(p.from), s1 = at(p); reserveLine(s0.px, s0.py, s1.px, s1.py); });
    const overlaps = (list, bx) => list.some((o) => bx.x < o.x + o.w && o.x < bx.x + bx.w && bx.y < o.y + o.h && o.y < bx.y + bx.h);
    const labelAt = (text, item, cls) => {
      const w = Math.min(200, text.length * 6.9 + 6);
      const spots = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [-1, -1], [1, 1], [-1, 1]];
      for (const loose of [false, true]) {
        for (const [sx, sy] of spots) {
          const cx = item.px + sx * (item.r + 6);
          const cy = item.py + sy * (item.r + 12);
          const bx = { x: sx > 0 ? cx : sx < 0 ? cx - w : cx - w / 2, y: cy - 10, w, h: 15 };
          if (bx.x < m.l || bx.x + bx.w > width - m.r || bx.y < m.t - 6 || bx.y + bx.h > bottom + 4) continue;
          if (overlaps(boxes, bx) || (!loose && overlaps(lineBoxes, bx))) continue;
          boxes.push(bx);
          return `<text class="${cls}" x="${f(sx > 0 ? bx.x : sx < 0 ? bx.x + w : cx)}" y="${f(cy + 4)}" text-anchor="${sx > 0 ? 'start' : sx < 0 ? 'end' : 'middle'}">${a.esc(text)}</text>`;
        }
      }
      return '';
    };
    const labels = plotted.filter((item) => item.kind === 'step')
      .map((item) => labelAt(item.p.c.k === 0 ? 'Start' : a.policyName(item.p.version), item, item.p.c.k === 0 ? 'audit-tl is-base' : 'audit-tl')).join('');
    // "Better" points to the top left from the first free corner.
    const betterSpots = [[left + 4, top + 12, 'start'], [right, bottom - 6, 'end'], [left + 4, bottom - 6, 'start'], [right, top + 12, 'end']];
    const betterAt = betterSpots.find(([bx, by, anchor]) => !overlaps(boxes, { x: anchor === 'start' ? bx : bx - 70, y: by - 12, w: 70, h: 16 }) && !overlaps(lineBoxes, { x: anchor === 'start' ? bx : bx - 70, y: by - 12, w: 70, h: 16 }));
    const better = betterAt ? `<text class="audit-better" x="${f(betterAt[0])}" y="${f(betterAt[1])}" text-anchor="${betterAt[2]}">↖ better</text>` : '';
    // A re-draw (after Enter or Space, a resize, a new render) keeps the keyboard on its point.
    const active = document.activeElement;
    const keep = active instanceof Element && svg.contains(active) && active.dataset.tradeK !== undefined
      ? { k: active.dataset.tradeK, kind: active.dataset.tradeKind } : ctx.st.focusPoint;
    // Dashed lines through the start, using the initial rates as a baseline:
    // a point above and left of both is better than the start on both rates.
    const start = steps[0];
    const base = start && start.c.k === 0 && inside(start)
      ? `<line class="audit-base" x1="${f(x(start.fpr))}" x2="${f(x(start.fpr))}" y1="${f(top)}" y2="${f(bottom)}"/><line class="audit-base" x1="${f(left)}" x2="${f(right)}" y1="${f(y(start.recall))}" y2="${f(y(start.recall))}"/>`
      : '';
    svg.innerHTML = `${defs}${grid}${band}${base}<g clip-path="url(#${idp}-plot)">${order}${rebases}${legs}${path}</g>${pointers.join('')}${pointMarks}${labels}${better}${hits}`;
    if (keep) {
      const el = svg.querySelector(`[data-trade-k="${keep.k}"][data-trade-kind="${keep.kind}"]`);
      if (el) { el.focus({ preventScroll: true }); ctx.st.focusPoint = null; }
    }
    const key = ctx.root.querySelector('.audit-trade-key');
    if (key) {
      key.innerHTML = [
        order ? `<span><svg viewBox="0 0 30 10" aria-hidden="true"><path class="audit-order" d="M1,5H29"/></svg>iteration order, including dropped ${ctx.thing}s</span>` : '',
        cycles.length > 1 ? `<span><svg viewBox="0 0 30 10" aria-hidden="true"><path class="audit-step-leg" d="M1,5H22"/><path class="audit-ah is-kept" d="M21,1L29,5L21,9z"/></svg>kept ${ctx.thing}</span>` : '',
        tries.some((t) => t.recall !== null) ? '<span><svg viewBox="0 0 30 10" aria-hidden="true"><path class="audit-try-leg" d="M1,5H22"/><path class="audit-ah is-try" d="M21,1.5L28,5L21,8.5z"/></svg>dropped candidate</span>' : '',
        band ? `<span><i class="audit-key-band${slack.recorded ? ' is-recorded' : ''}"></i>${slack.recorded ? `where the gate could keep iteration ${a.esc(picked.k)}’s candidate` : 'where a what-if gate would keep it'}</span>` : '',
        rebased.length ? '<span><svg viewBox="0 0 30 10" aria-hidden="true"><path class="audit-rebase" d="M1,5H29"/></svg>measured again by the gate</span>' : '',
        base ? '<span><i class="audit-key-base"></i>the start: above and left of both lines is better on both</span>' : '',
        pointers.length ? '<span>Lines connect crowded labels to their measured positions</span>' : '',
        gains.size ? '<span>Dashed rings mark the largest improvements</span>' : '',
        cycles.length > 1 ? '<span>Numbers are iterations</span>' : ''
      ].filter(Boolean).join('');
    }
    const missing = tries.filter((t) => t.recall === null).length;
    const note = ctx.root.querySelector('.audit-trade-missing');
    if (note) note.textContent = missing ? `${plural(missing, 'iteration')} without a scored candidate ${missing === 1 ? 'is' : 'are'} not plotted; the panel beside the plot still tells ${missing === 1 ? 'its' : 'their'} story.` : '';
    renderStory(ctx);
  }

  // The story of one cycle, beside the plot: what moved, what the edit changed, what led to it and
  // why the gate decided. It follows the picked cycle; hovering or focusing a point shows that one.
  function storyHtml(a, exp, ctx, k) {
    const { esc, fmtPct, deltaChip, flowHtml } = a;
    const cycles = closed(exp);
    const c = cycles.find((x) => x.k === k) || cycles[cycles.length - 1];
    if (!c) return '';
    const { steps, tries } = tradeData(a, exp, cycles, ctx.st.tradeWho);
    const p = [...steps, ...tries].find((item) => item.c.k === c.k && (c.k === 0 || item.from))
      || [...steps, ...tries].find((item) => item.c.k === c.k) || null;
    const at = cycles.indexOf(c);
    const prevC = at > 0 ? cycles[at - 1] : null;
    const nextC = at >= 0 && at < cycles.length - 1 ? cycles[at + 1] : null;
    const kept = c.k > 0 && steps.includes(p);
    const { stackKs, groups, summary } = stepRules(c, cycles);
    const chip = c.k === 0 ? '<span class="ui-chip">start</span>'
      : kept ? `<span class="ui-chip ui-chip--good">kept</span>`
        : c.status === 'stacked' ? '<span class="ui-chip ui-chip--cool">in a stack</span>'
          : c.status === 'no_misalignments' ? '<span class="ui-chip">nothing to fix</span>'
            : '<span class="ui-chip ui-chip--risk">not kept</span>';
    const parts = [];
    // A step of the program itself, which adds pairs of labels with their hard cases and not a word.
    const pairs = a.pairsAdded?.(c) || '';
    const own = pairs ? {
      learned: `<h5>${kept ? 'Kept together' : 'Tried together'}</h5><p class="audit-story-key-title"><i>+</i><b>${esc(pairs)}</b></p><p class="audit-story-small">The measured change comes from the second look: an image in doubt is read again, next to labeled images of both answers. The pairs only note where the model was in doubt.</p>`,
      cause: 'No model wrote this change. Each pair holds its hard cases: labeled training images on which the model was in doubt between the two.'
    } : c.k > 0 ? ctx.tell?.(c, kept) : null;
    if (own?.learned) parts.push(`<div class="audit-story-key${kept ? ' is-kept' : ''}">${own.learned}</div>`);
    // The key rule first: what this step learned, in the policy's own words (filled in below).
    const key = own ? null : keyRuleOf(groups);
    // No draft passed the training check, or the run stopped first: no rule reached a gate.
    const noGate = c.k > 0 && !kept && c.status !== 'stacked' && !Object.keys(c.gate || {}).length;
    const structureFailed = noGate && c.draft_validation?.at(-1)?.passed === false;
    const screenFailed = noGate && c.draft_screen?.screens?.length && !c.draft_screen.passed;
    if (key) {
      const others = groups.filter((r) => r !== key);
      const before = at > 0 ? a.versionInForceAfter(prevC.k) : '';
      const head = kept ? (stackKs || others.length ? 'Kept together' : 'Kept rule') : c.status === 'stacked' ? 'Rule waiting in a stack'
        : structureFailed ? 'Draft rejected before scoring' : screenFailed ? 'Draft that failed the training check' : noGate ? 'Draft that never reached the gate' : 'Rule it tried';
      const kindWord = key.change === 'added' ? 'new rule' : key.change === 'modified' ? 'edited rule' : key.change === 'removed' ? 'removed' : '';
      const together = stackKs || others.length
        ? 'These edits were evaluated together. The measured change applies to the whole group.' : '';
      parts.push(`<div class="audit-story-key${kept ? ' is-kept' : ''}"${kept && p?.version && key.change !== 'removed' ? ` data-key-id="${esc(String(key.id).split('/').pop())}" data-key-after="${esc(p.version)}" data-key-before="${esc(before)}" data-key-change="${esc(key.change || '')}"` : ''}>
          <h5>${head}</h5>
          <p class="audit-story-key-title"><i>${esc(CHANGE_MARK[key.change] || '·')}</i><b>${esc(key.title)}</b>${kindWord ? `<small>${kindWord}${stackKs ? ` · ${key.ks.length > 1 ? `iterations ${esc(key.ks.join(', '))}` : `iteration ${esc(key.k)}`}` : ''}</small>` : ''}</p>
          ${summary ? `<p>${esc(titled(summary))}</p>` : ''}
          ${kept && key.change !== 'removed' ? '<div class="audit-story-quote"><small>Reading the rule…</small></div>' : ''}
          ${together ? `<p class="audit-story-small">${esc(together)}</p>` : ''}
        </div>`);
    }
    if (p && p.recall !== null) {
      const from = c.k === 0 ? null : p.from;
      const row = (name, b, v, lowerBetter) => {
        const d = rateDigits(b, v);
        return `<div class="audit-story-rate"><i>${name}</i><b>${from ? `${flowHtml(fmtPct(b, d), fmtPct(v, d))} ${deltaChip(b, v, { lowerBetter, digits: d })}` : fmtPct(v, d)}</b></div>`;
      };
      parts.push(`<div class="audit-story-rates">${row('Recall', from?.recall, p.recall, false)}${row('False positives', from?.fpr, p.fpr, true)}</div>`);
      if (typeof p.n === 'number') parts.push(`<p class="audit-story-small">${p.gate ? `As the gate measured them, on ${p.basis === 'all' ? `all ${esc(p.n)} validation images` : `the ${esc(p.n)} validation images both versions decided`}` : p.ties ? `On all ${p.n.toLocaleString('en-US')} validation images. A tie counts as a miss` : `On the ${p.n.toLocaleString('en-US')} validation images ${ctx.st.tradeWho === 'system' ? 'the panel' : 'this judge'} decided`}${from ? `, from ${kept || c.k === 0 ? `the ${ctx.whole} before it` : `the ${ctx.whole} it was tried on`}` : ''}.</p>`);
    }
    if (c.k === 0) {
      parts.push(`<p>What the run started from: ${esc(a.startName(exp))}.${cycles.length > 1 ? ' Every later point is measured against the step before it.' : ''}</p>`);
    } else {
      // What led to it: the training mistakes the drafter worked from.
      const nWrong = typeof c.n_misaligned === 'number' ? c.n_misaligned : null;
      const shown = Array.isArray(c.anchors) ? c.anchors.length : Array.isArray(c.anchor_ids) ? c.anchor_ids.length : null;
      const cause = own?.cause ? [own.cause] : [];
      const packet = c.drafter_evidence;
      const lasting = c.repeated_mistakes;
      // Since the second growth round many writers draft at once, each from its own kind of mistake,
      // and an iteration can check what an earlier one wrote.
      const pooled = exp.pool?.length > 0, sheets = c.pool?.sheets?.length;
      // The program makes the rules that count and those that show labeled images. No model writes them.
      const made = pooled ? exp.pool.filter((d) => d.step === c.k && (d.by_example || d.by_count)) : [], shows = made.filter((d) => d.by_example).length;
      // In a run on pairs of labels each writer has one pair and hands in up to three texts (docs/GROWTH-ALGORITHM.md).
      const onPairs = pooled && (exp.cycles || []).map((one) => one.status === 'accepted' && a.pairsAdded?.(one)).find(Boolean);
      const wrote = onPairs ? exp.pool.filter((d) => d.step === c.k).length : 0, alone = sheets === 1;
      if (lasting) cause.push(`${plural(lasting.wrong_once, 'training image')} got a wrong answer in the first reading, ${lasting.wrong_every_time} in all ${lasting.readings}. ${pooled && !sheets ? 'Only mistakes that repeated were used to make a rule.' : 'The drafter saw only mistakes that repeated.'}`);
      else if (nWrong !== null) cause.push(`${plural(nWrong, 'training image')} had an error or split vote.`);
      if (onPairs && sheets) cause.push(`${alone ? 'One writer' : `${sheets} writers`} drafted ${plural(wrote, 'rule')}${alone ? '' : ', each writer'} for one pair of ${onPairs.split(' of ')[1]}, from mistakes that were left there and images that were read right.`);
      else if (pooled && !pairs) cause.push(sheets ? `${alone ? 'One writer' : `${sheets} writers`} drafted a rule each, from one kind of repeated mistake and similar images that were read right.` : made.length ? '' : 'Nobody wrote a new rule here: the run checked drafts of earlier iterations.');
      else if (shown) cause.push(`The drafter received ${plural(shown, 'written example')} from those cases.`);
      if (made.length) cause.push(`The program itself made ${[shows && `${plural(shows, sheets ? 'more draft' : 'draft')} with labeled training images`, made.length > shows && `${plural(made.length - shows, sheets && !shows ? 'more draft' : 'draft')} on how sure a judge must be`].filter(Boolean).join(' and ')}.`);
      if (packet?.mode === 'text_only') cause.push('This draft used text alone.');
      if (packet?.mode === 'text_and_images') {
        cause.push(`Images attached for ${packet.misaligned_images} difficult and ${packet.aligned_images} correct examples.`);
      }
      const screen = c.draft_screen;
      const check = structureCheck(c);
      if (check) cause.push(check);
      if (pooled && screen) cause.push(screen.n_drafts > 0 ? `${screen.n_drafts === 1 ? 'The best draft' : `The best ${screen.n_drafts} drafts`} got the full check on the training images${screen.passed ? '' : screen.n_drafts === 1 ? ' and did not pass' : ' and none passed'}.` : 'No draft did well enough in its first try to get the full check.');
      else if (screen && screen.n_drafts > 0) cause.push(screen.passed ? `Its draft passed the check on the training images${screen.n_drafts > 1 ? ` on try ${screen.n_drafts}` : ''}.` : `No draft passed the check on the training images in ${plural(screen.n_drafts, 'try', 'tries')}.`);
      if (cause.length) parts.push(`<div class="audit-story-sec"><h5>What led to it</h5><p>${esc(cause.filter(Boolean).join(' '))}</p></div>`);
      const drafts = pooled && window.rushGrowthMap?.draftList(exp, c.k, 'graph');
      if (drafts) parts.push(`<div class="audit-story-sec">${drafts}</div>`);
      // Every change, when there is more than the key rule; a stacked gate judged the drafts of
      // several cycles together.
      if (!own && groups.length > 1) {
        parts.push(`<div class="audit-story-sec"><h5>All ${groups.length} changes${stackKs ? ` · drafts of iterations ${esc(stackKs.join(', '))}` : ''}</h5><ul class="audit-story-rules">${groups.slice(0, 6).map((r) => `<li><i title="${esc(r.change || '')}">${esc(CHANGE_MARK[r.change] || '·')}</i><span>${esc(r.title)}${stackKs ? ` <small>${r.ks.length > 1 ? 'iterations' : 'iteration'} ${esc(r.ks.join(', '))}</small>` : ''}</span></li>`).join('')}${groups.length > 6 ? `<li><i>·</i><span>${groups.length - 6} more</span></li>` : ''}</ul></div>`);
      }
      // Why the gate decided.
      const reason = rateGate(c.gate)?.rule?.reason;
      const why = c.status === 'stacked'
        ? `Its draft waited for the next drafts${typeof c.stack_gated_at === 'number' ? `; the gate judged the stack in iteration ${c.stack_gated_at}${c.stack_outcome ? `: ${c.stack_outcome}` : ''}` : ''}.`
        : ruleWords(reason) || c.gate?.rationale || failure(c)?.long || own?.why || '';
      // The rule's reason has the counts already, except when only a rate decided.
      const facts = /image\(s\)/.test(reason) ? null : flipFacts(c.gate);
      const flips = !facts ? '' : facts.sum
        ? `${movedWords(facts.sum, facts.good, facts.bad, 'validation image')}${facts.p !== null ? ` (p ${pText(facts.p)})` : ''}.`
        : `${plural(facts.good, 'validation image')} went wrong → right and ${facts.bad} right → wrong${facts.p !== null ? ` (sign test p ${pText(facts.p)})` : ''}.`;
      if (why || flips) parts.push(`<div class="audit-story-sec"><h5>${kept ? 'Why the gate kept it' : c.status === 'stacked' ? 'Why the gate waited' : c.gate ? 'Why the gate decided so' : 'Why it ended early'}</h5>${why ? `<p>${esc(why.length > 320 ? `${why.slice(0, 319)}…` : why)}</p>` : ''}${flips ? `<p class="audit-story-small">${esc(flips)}</p>` : ''}</div>`);
    }
    if (!p || p.recall === null) {
      if (c.k > 0 && c.status !== 'stacked') parts.unshift('<p class="audit-story-small">No point on the plot: this iteration has no scored candidate.</p>');
    }
    const nav = `<div class="audit-story-nav">
        <button type="button" class="ui-btn" data-story-step="${prevC ? prevC.k : ''}"${prevC ? '' : ' disabled'} aria-label="Previous iteration">‹ ${prevC ? (prevC.k === 0 ? 'Start' : `Iteration ${esc(prevC.k)}`) : 'Start'}</button>
        <button type="button" class="ui-btn" data-story-step="${nextC ? nextC.k : ''}"${nextC ? '' : ' disabled'} aria-label="Next iteration">${nextC ? `Iteration ${esc(nextC.k)}` : 'Last'} ›</button>
        ${c.k > 0 ? `<button type="button" class="ui-btn" data-story-open="${c.k}">Open ${esc(ctx.opens)}</button>` : ''}
      </div>`;
    return `<header class="audit-story-head"><b>${c.k === 0 ? 'Start' : `Iteration ${esc(c.k)}`}</b>${chip}</header>${parts.join('')}${nav}`;
  }
  function renderStory(ctx = MAIN) {
    const box = ctx.root.querySelector('.audit-story');
    if (!box) return;
    const a = apiOf(ctx);
    const exp = a?.run();
    if (!a || !exp) { box.innerHTML = ''; return; }
    const cycles = closed(exp);
    const pinned = a.selectedK() ?? cycles[cycles.length - 1]?.k;
    const k = ctx.st.previewK ?? pinned;
    box.classList.toggle('is-preview', ctx.st.previewK != null && ctx.st.previewK !== pinned);
    // Opening the list of drafts makes the plot measure itself again. The story then stays as it is.
    const story = storyHtml(a, exp, ctx, k);
    if (box.firstChild && ctx.st.story === story) return;
    ctx.st.story = story;
    const listed = box.querySelector('.gm-list')?.open;
    box.innerHTML = story;
    if (listed) box.querySelector('.gm-list')?.setAttribute('open', '');
    fillKeyRule(box, exp);
  }
  // Hovering or focusing a point shows its story; leaving it shows the picked cycle again.
  function previewStory(el, ctx = MAIN) {
    const k = el ? Number(el.dataset.tradeK) : null;
    if ((ctx.st.previewK ?? null) === k) return;
    ctx.st.previewK = k;
    renderStory(ctx);
  }

  // ---- the case file ------------------------------------------------------------------

  function duration(c) {
    const start = Date.parse(c.started_at || '');
    const end = Date.parse(c.closed_at || '');
    if (!Number.isFinite(start) || !Number.isFinite(end) || end < start) return '';
    const s = Math.round((end - start) / 1000);
    return s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`;
  }

  function when(iso) {
    const t = Date.parse(iso || '');
    if (!Number.isFinite(t)) return '';
    return new Date(t).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' }) + ' UTC';
  }

  function step(n, key, title, summary, body, tag = '') {
    return `<li class="audit-step audit-step--${key}">
        <span class="audit-step-mark" aria-hidden="true">${n}</span>
        <div class="audit-step-main">
          <div class="audit-step-head"><h4>${title}</h4>${tag}</div>
          ${summary ? `<p class="audit-step-sum">${summary}</p>` : ''}
          ${body}
        </div>
      </li>`;
  }

  // The panel is the judges' majority vote; the rest of the site calls it "System (majority)".
  const who = (a, s) => (s === 'system' ? 'Panel (majority vote)' : a.seriesName(s));

  // One table for the baseline and for a cycle: recall, false positive rate, macro F1 and the number
  // of images each version's scores rest on. With after missing, a single value per cell.
  function scoreTable(a, exp, before, after, scorers, label) {
    const { esc, flowHtml, fmtPct, deltaChip } = a;
    const cls = positiveClass(exp);
    const names = rateNames(cls);
    const ordered = scorers.filter((s) => s !== 'system');
    const cell = (b, v, lowerBetter) => {
      if (typeof b !== 'number' && typeof v !== 'number') return '<td>—</td>';
      const d = rateDigits(b, v);
      if (!after) return `<td>${fmtPct(b, d)}</td>`;
      if (typeof v !== 'number') return `<td>${fmtPct(b, d)} <small>before</small></td>`;
      if (typeof b !== 'number') return `<td>${fmtPct(v, d)}</td>`;
      return `<td>${flowHtml(fmtPct(b, d), fmtPct(v, d))} ${deltaChip(b, v, { lowerBetter, digits: d })}</td>`;
    };
    const count = (b, v) => {
      if (!after) return `<td>${typeof b === 'number' ? esc(b) : '—'}</td>`;
      return `<td>${typeof b === 'number' && typeof v === 'number' && b !== v ? flowHtml(esc(b), esc(v)) : esc(v ?? b ?? '—')}</td>`;
    };
    const rows = scorers.map((s) => {
      const b = before?.[s];
      const v = after?.[s];
      const rb = rates(b, cls);
      const rv = rates(v, cls);
      return `<tr class="${s === 'system' ? 'is-system' : ''}"><th scope="row">${a.seriesKey(a.seriesLook(s, ordered))}${esc(who(a, s))}</th>`
        + `${cell(rb.recall, rv.recall, false)}${cell(rb.fpr, rv.fpr, true)}${cell(b?.macro_f1, v?.macro_f1, false)}${count(b?.n, v?.n)}</tr>`;
    }).join('');
    const sub = cls ? `<small>${esc(names.short)}</small>` : '<small>macro</small>';
    return `<div class="audit-table-wrap" tabindex="0" role="region" aria-label="${esc(label)}">
        <table class="audit-table">
          <thead><tr><th scope="col">Judge</th><th scope="col" title="${esc(names.recall)}: higher is better">Recall ${sub}</th><th scope="col" title="${esc(names.fpr)}: lower is better">False positives ${sub}</th><th scope="col">Macro F1</th><th scope="col" title="Validation images the judge or the panel gave an answer for">Images</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
  }

  function effectHtml(a, exp, c, prev) {
    const { esc, fmtPct, deltaChip } = a;
    const before = prev?.metrics?.test || {};
    const after = c.metrics?.test_candidate;
    if (!after) {
      const failed = failure(c);
      // The edit step already says why a failed cycle has no candidate.
      return c.status === 'stopped' ? '<p class="hint">The run stopped before the candidate was scored.</p>'
        : failed ? '' : '<p class="hint">No candidate scores were stored for this iteration.</p>';
    }
    const scorers = a.runScorers([c]).filter((s) => before[s] || after[s]);
    if (!scorers.length) return '<p class="hint">No validation scores were stored for this iteration.</p>';
    // A judge left the panel's vote between the two scores: its before and after are different panels.
    const panel = a.panelLeftOut ? a.panelLeftOut(exp) : null;
    const left = panel && prev && !panel.same(prev.k, c.k)
      ? panel.at(c.k).filter((m) => !panel.at(prev.k).includes(m)) : [];
    if (left.length) {
      const who = a.modelName ? left.map(a.modelName) : left;
      const g = c.gate || {};
      const sideBySide = typeof g.recall_before === 'number' && typeof g.recall_after === 'number'
        ? ` The gate scored both versions without ${esc(who.join(' and '))}: recall ${fmtPct(g.recall_before)} to ${fmtPct(g.recall_after)}, false positives ${fmtPct(g.fpr_before, rateDigits(g.fpr_before, g.fpr_after))} to ${fmtPct(g.fpr_after, rateDigits(g.fpr_before, g.fpr_after))}.` : '';
      const beforeKept = { ...before };
      delete beforeKept.system;
      return `${scoreTable(a, exp, beforeKept, after, scorers, 'Validation scores before and after this edit')}`
        + `<p class="audit-note">From this iteration the panel's vote leaves out ${esc(who.join(' and '))}, so the Panel row shows only the score after: the one before came from a vote that still counted ${left.length === 1 ? 'it' : 'them'}.${sideBySide}</p>`;
    }
    // The gate compares only the images both versions decided; this table uses every image each
    // version decided. Say so when the counts differ, or the two steps seem to disagree.
    const cmp = c.gate?.comparison || {};
    const nb = before.system?.n;
    const na = after.system?.n;
    const nc = cmp.n_common;
    const gateSide = gateBasis(c.gate) === 'all'
      ? `The gate counted all ${nc} validation images, an undecided one as not flagged`
      : `The gate compared only the ${nc} images both versions decided`;
    const note = typeof nc === 'number' && (nc !== nb || nc !== na)
      ? `<p class="audit-note">The panel's scores here rest on ${typeof nb === 'number' ? nb : '?'} images before and ${typeof na === 'number' ? na : '?'} after: every image where most judges gave an answer. ${gateSide}, so its numbers can differ from these.</p>` : '';
    // Classes whose panel F1 moved by half a point or more.
    const pcB = before.system?.per_class || {};
    const pcA = after.system?.per_class || {};
    const moved = Object.keys({ ...pcB, ...pcA }).map((cls) => {
      const b = pcB[cls]?.f1;
      const v = pcA[cls]?.f1;
      return typeof b === 'number' && typeof v === 'number' && Math.abs(v - b) >= 0.005 ? [cls, b, v] : null;
    }).filter(Boolean).sort((x, y) => Math.abs(y[2] - y[1]) - Math.abs(x[2] - x[1]));
    const classes = moved.length
      ? `<p class="audit-classes"><span class="ui-kicker">F1 by label</span>${moved.map(([cls, b, v]) => `<span class="audit-class ${v > b ? 'is-up' : 'is-down'}" title="Panel F1 for ${esc(cls)}: ${fmtPct(b)} before, ${fmtPct(v)} after"><b>${esc(window.rushStudyFormat?.label(cls) || cls)}</b>${deltaChip(b, v)}</span>`).join('')}</p>`
      : '<p class="audit-classes hint">No class moved by half a point or more.</p>';
    return `${scoreTable(a, exp, before, after, scorers, 'Validation scores before and after this edit')}${note}${classes}`;
  }

  function editHtml(a, c, version) {
    const { esc } = a;
    const files = c.edit_summary || [];
    if (!files.length) return '<p class="hint">The drafter proposed no change in this iteration.</p>';
    const kept = c.status === 'accepted';
    const titles = new Map(learned(c).map((row) => [String(row.id).split('/').pop(), row.title]));
    const chips = files.map((e) => {
      const id = String(e.path || '').replace(/\.md$/, '');
      const open = kept && e.change !== 'removed'
        ? `<button type="button" class="audit-node-open" data-audit-node="${esc(id)}" data-version="${esc(version)}">Open in graph</button>` : '';
      return `<li class="audit-file is-${esc(e.change)}">${a.changeChip(e.change)}<b>${esc(titles.get(id.split('/').pop()) || ruleName(id))}</b>${open}</li>`;
    }).join('');
    return `<ul class="audit-files">${chips}</ul>
      <details class="audit-diff" data-audit-diff>
        <summary>${a.icon('chevron')}Read the text${files.length === 1 ? '' : 's'}</summary>
        <div class="audit-diff-body"><p class="hint">Loading the text…</p></div>
      </details>`;
  }

  function gateHtml(a, exp, c) {
    const { esc, fmtPct, deltaChip, flowHtml } = a;
    const g = c.gate;
    const failed = failure(c);
    if (!g) {
      if (c.status === 'stopped') return '<p class="hint">The run stopped before the gate decided.</p>';
      return `<p class="hint">${failed ? 'Nothing reached the gate: the iteration ended at the step before.' : 'No gate record for this iteration.'}</p>`;
    }
    // The metric is a requirement only where the run's mode makes it one (not with agent_only or off).
    const metricDecides = gateRule(exp).metricDecides && g.decided_by !== 'gate_off';
    if (rateGate(g)) return rateGateHtml(a, exp, c, g, metricDecides);
    const cmp = g.comparison || {};
    const n = cmp.n_common ?? cmp.n_after;
    const coverage = cmp.n_expected
      ? `<span class="audit-kv" title="Validation images both the policy in force and the candidate decided"><i>Compared on</i><b>${esc(n ?? '—')} of ${esc(cmp.n_expected)} images</b></span>` : '';
    const flags = (g.risk_flags || []).map((flag) => `<span class="ui-chip ui-chip--risk">${esc(String(flag).replace(/[_-]/g, ' '))}</span>`).join('');
    // The agent writes a rationale even when the metric rule decided before it.
    const agentWrote = !!g.raw_response || ['gate_agent', 'gate_agent_veto'].includes(g.decided_by);
    const footer = agentWrote && g.gate_model
      ? `Gate agent ${a.modelHtml(g.gate_model)}${g.decided_by === 'metric_rule' ? ', though the metric rule decided' : ''}`
      : 'Recorded by the run';
    const rationale = g.rationale ? `<blockquote class="audit-quote"><p>${esc(g.rationale)}</p><footer>${footer}</footer></blockquote>` : '';
    return `<div class="audit-kvs">
        <span class="audit-kv"><i>${metricDecides ? 'Metric' : 'Metric, for information'}</i><b>${esc(metricLabel(g.metric))}</b></span>
        <span class="audit-kv"><i>Before and after</i><b>${flowHtml(fmtPct(g.value_before, 2), fmtPct(g.value_after, 2))} ${deltaChip(g.value_before, g.value_after, { digits: 2 })}</b></span>
        ${metricDecides ? `<span class="audit-kv"><i>Needed</i><b>more than +${esc(((g.epsilon || 0) * 100).toFixed(2))} points</b></span>` : ''}
        ${coverage}
      </div>
      ${rationale}
      ${flags ? `<p class="audit-flags"><span class="ui-kicker">Risk flags</span>${flags}</p>` : ''}`;
  }

  function rateGateHtml(a, exp, c, g, metricDecides) {
    const { esc, fmtPct, deltaChip, flowHtml } = a;
    const rule = g.rule || {};
    const cmp = g.comparison || {};
    const basis = cmp.rates_basis ? String(cmp.rates_basis).replace(/_/g, ' ') : '';
    const mark = (ok) => (ok === true ? '<span class="audit-ok is-ok" title="Within the tolerance">within</span>'
      : ok === false ? '<span class="audit-ok is-bad" title="Outside the tolerance">outside</span>' : '');
    const pts = (v) => (typeof v === 'number' ? `${+(v * 100).toFixed(2)} points` : '—');
    const anchor = rule.anchor && typeof rule.anchor === 'object' ? rule.anchor : null;
    const full = rule.first_reading;
    // Which term set the slack: relative, absolute or the image floor.
    const slackTitle = (before, unit, which) => {
      const terms = [];
      const fixed = rule[which === 'recall' ? 'recall_tol' : 'fpr_tol'] ?? g[which === 'recall' ? 'recall_tol' : 'fpr_tol'];
      if (typeof fixed === 'number' && fixed > 0) terms.push(`fixed amount: ${pts(fixed)}`);
      if (typeof rule.rel_tol === 'number' && rule.rel_tol > 0 && typeof before === 'number') terms.push(`${+(rule.rel_tol * 100).toFixed(2)}% of the value before: ${pts(rule.rel_tol * before)}`);
      if (rule.abs_tol > 0) terms.push(`absolute tolerance: ${pts(rule.abs_tol)}`);
      if (rule.min_items > 0 && typeof unit === 'number') terms.push(`${rule.min_items === 1 ? 'one image' : `${rule.min_items} images`} on the compared set: ${pts(rule.min_items * unit)}`);
      return terms.length > 1 ? `The largest of ${terms.join('; ')}` : terms[0] || '';
    };
    const flags = (g.risk_flags || []).map((flag) => `<span class="ui-chip ui-chip--risk">${esc(String(flag).replace(/[_-]/g, ' '))}</span>`).join('');
    // Under the metric rule alone the run copies the rule's reason into the rationale: say it once.
    const agentWrote = !!g.gate_model && (!!g.raw_response || ['gate_agent', 'gate_agent_veto'].includes(g.decided_by));
    const rationale = g.rationale && agentWrote && g.rationale !== rule.reason
      ? `<blockquote class="audit-quote"><p>${esc(g.rationale)}</p><footer>Gate agent ${a.modelHtml(g.gate_model || '')}${g.decided_by === 'metric_rule' ? ', though the rule decided' : ''}</footer></blockquote>` : '';
    return `<div class="audit-kvs">
        <span class="audit-kv"><i${basis ? ` title="${esc(basis)}"` : ''}>Recall</i><b>${flowHtml(fmtPct(g.recall_before, 1), fmtPct(g.recall_after, 1))} ${deltaChip(g.recall_before, g.recall_after)}</b><small title="${esc(slackTitle(g.recall_before, rule.recall_unit, 'recall'))}">may fall ${pts(rule.recall_slack)} ${mark(rule.recall_ok)}</small></span>
        <span class="audit-kv"><i${basis ? ` title="${esc(basis)}"` : ''}>False positives</i><b>${flowHtml(fmtPct(g.fpr_before, rateDigits(g.fpr_before, g.fpr_after)), fmtPct(g.fpr_after, rateDigits(g.fpr_before, g.fpr_after)))} ${deltaChip(g.fpr_before, g.fpr_after, { lowerBetter: true, digits: rateDigits(g.fpr_before, g.fpr_after) })}</b><small title="${esc(slackTitle(g.fpr_before, rule.fpr_unit, 'fpr'))}">may rise ${pts(rule.fpr_slack)} ${mark(rule.fpr_ok)}</small></span>
        ${flipsKv(g, esc)}
      </div>
      <details class="audit-more"><summary>More numbers</summary><div class="audit-kvs">
        ${reaskKv(c, esc)}
        ${full ? `<span class="audit-kv" title="Later readings ask again only about images whose answer changed. This one covers them all, so it has to keep to the same tolerance."><i>First reading of all images</i><b>${flowHtml(fmtPct(full.recall_before, 1), fmtPct(full.recall_after, 1))} <span class="audit-kv-sub">recall</span></b><b>${flowHtml(fmtPct(full.fpr_before, rateDigits(full.fpr_before, full.fpr_after)), fmtPct(full.fpr_after, rateDigits(full.fpr_before, full.fpr_after)))} <span class="audit-kv-sub">false positives</span></b></span>` : ''}
        ${anchor ? `<span class="audit-kv" title="The same tolerance against the policy the run started from, so small allowed losses cannot add up"><i>Against the start</i><b>${flowHtml(fmtPct(anchor.recall_start, 1), fmtPct(anchor.recall_candidate, 1))} <span class="audit-kv-sub">recall</span></b><b>${flowHtml(fmtPct(anchor.fpr_start, rateDigits(anchor.fpr_start, anchor.fpr_candidate)), fmtPct(anchor.fpr_candidate, rateDigits(anchor.fpr_start, anchor.fpr_candidate)))} <span class="audit-kv-sub">false positives</span></b><small>${mark(anchor.ok)}</small></span>` : ''}
        ${comparedKv(a, g)}
        ${Array.isArray(g.system_exclude) && g.system_exclude.length ? `<span class="audit-kv" title="Judges the gate leaves out of the panel's vote, fixed when the run started"><i>Left out of the vote</i><b>${g.system_exclude.map((m) => esc(a.seriesName(m))).join(', ')}</b></span>` : ''}
        <span class="audit-kv"><i>Macro F1, for information</i><b>${flowHtml(fmtPct(g.value_before, 2), fmtPct(g.value_after, 2))} ${deltaChip(g.value_before, g.value_after, { digits: 2 })}</b></span>
      </div></details>
      ${rule.reason ? `<p class="audit-rule${rule.pass ? ' is-pass' : ' is-fail'}"><b>${metricDecides ? 'The rule' : 'The rule, for information'}:</b> ${esc(ruleWords(rule.reason))}</p>` : ''}
      ${rationale}
      ${flags ? `<p class="audit-flags"><span class="ui-kicker">Risk flags</span>${flags}</p>` : ''}`;
  }

  function idsHtml(a, exp, c) {
    const { esc } = a;
    const rows = [
      ['Run', exp.experiment_id],
      ['Iteration seed', c.cycle_seed],
      ['Training run', c.train_run_id],
      ['Candidate run', c.candidate_run_id],
      ['Recheck in original image groups', typeof exp.gate_reask_original_groups === 'boolean'
        ? (exp.gate_reask_original_groups ? 'On' : 'Off') : null],
      ['Proposal', c.proposal_id],
      ['Policy before', c.generator_before],
      ['Policy after', c.generator_after]
    ].filter(([, v]) => v !== undefined && v !== null && v !== '');
    return `<details class="audit-more"><summary>Record numbers</summary><dl class="audit-ids">${rows.map(([k, v]) => `<div><dt>${k}</dt><dd><code>${esc(v)}</code></dd></div>`).join('')}</dl></details>`;
  }

  function caseHtml(a, exp, cycles, c) {
    const { esc, flowHtml, fmtUsd } = a;
    const base = c.k === 0;
    const kept = c.status === 'accepted';
    const prev = cycles[cycles.indexOf(c) - 1] || null;
    const before = a.versionInForceAfter(prev ? prev.k : 0);
    const after = a.versionInForceAfter(c.k);
    const judges = (exp.judge_models || []).map((m) => a.modelHtml(m)).join(', ');
    const times = [when(c.started_at), duration(c) ? `took ${duration(c)}` : ''].filter(Boolean).join(' · ');
    const versionFlow = base ? '' : kept ? flowHtml(esc(a.policyName(before)), esc(a.policyName(after))) : `<b>${esc(a.policyName(after))}</b> <small>unchanged</small>`;
    const head = `<div class="audit-case-head">
        <div>
          <p class="ui-kicker">${base ? 'Start' : `Iteration ${esc(c.k)}`} ${base ? '' : outcomeChip(c)}</p>
          <h3 class="audit-case-title">${base ? `What the run began with: ${esc(a.startName(exp))}` : kept ? 'An edit the run kept' : c.status === 'stopped' ? 'An iteration the run stopped in' : c.status === 'no_misalignments' ? 'An iteration with nothing to fix' : failure(c) && !c.gate ? 'An iteration that ended before the gate' : 'An edit the run tried and dropped'} <span class="audit-case-version">${versionFlow}</span></h3>
          ${times ? `<p class="audit-case-time">${esc(times)}</p>` : ''}
        </div>
        <div class="audit-case-actions">
          <button type="button" class="ui-btn" data-audit-graph="${esc(after)}">${a.icon('out')}Open in the graph</button>
          ${base ? '' : `<button type="button" class="ui-btn" data-audit-download="cycle" data-k="${esc(c.k)}" title="Save this iteration's record as a JSON file">${a.icon('down')}Iteration record</button>`}
        </div>
      </div>`;
    if (base) {
      return `${head}<ol class="audit-steps">
        ${step(1, 'effect', 'Baseline scores', `Before any edit, ${judges || 'the judges'} labelled the validation set.`, effectBaseline(a, exp, c))}
      </ol>`;
    }
    const failed = failure(c);
    const stored = (c.anchors || c.anchor_ids || []).length;
    const batch = (c.train_ids || []).length;
    const wrong = c.n_misaligned ?? (Array.isArray(c.anchors) && c.anchors.length ? c.anchors.length : null);
    const aligned = (c.aligned_anchors || []).map((image) => ({ ...image, k: c.k }));
    // The mistakes to learn from can come from a part of the batch. The rest only checks the drafts.
    const [alone, ...more] = Object.entries(c.metrics?.train || {}).filter(([who]) => who !== 'system').map(([, scores]) => scores);
    const partly = c.repeated_mistakes && alone && !more.length && (1 - alone.accuracy) * alone.n > c.repeated_mistakes.wrong_once * 1.2;
    // A step of the program itself, which adds pairs of labels with their hard cases and not a word.
    const pairs = a.pairsAdded?.(c) || '';
    const drafter = exp.drafter_model ? a.modelHtml(a.withEffort(exp.drafter_model, exp.drafter_effort)) : 'The drafter';
    // A draft that the program made itself: its labeled images, or a count of how sure a judge must be.
    const byProgram = (screen) => { const draft = screen?.rule_id && exp.pool?.find((d) => d.rule_id === screen.rule_id); return draft?.by_example ? 'images' : draft?.by_count ? 'count' : ''; };
    const screens = c.draft_screen?.screens || [], shown = byProgram(screens[0]) === 'images';
    const thought = byProgram(screens.at(-1)) ? 0 : c.drafter?.reasoning_tokens;
    const proposed = c.n_changes_proposed ?? (c.edit_summary || []).length;
    const applied = c.n_changes_applied ?? proposed;
    const g = c.gate || {};
    const [decision, decisionCls] = DECISION[g.decision] || ['No decision', 'is-none'];
    const gateCost = typeof g.cost_usd === 'number' && g.cost_usd > 0 ? ` The gate's own call cost ${fmtUsd(g.cost_usd)}.` : '';
    const review = c.review
      ? `<p>SME review: <b>${esc(c.review.verdict)}</b>${c.review.reviewer ? ` by ${esc(c.review.reviewer)}` : ''}${c.review.comment ? `. “${esc(c.review.comment)}”` : ''}</p>`
      : '<p>No SME review of this decision yet. Reviews are recorded on the <a href="#run-history">Run page</a>.</p>';
    const record = (n) => step(n, 'record', 'Review and record', `This iteration cost ${typeof c.cost_usd === 'number' ? fmtUsd(c.cost_usd) : 'an unrecorded amount'}.${gateCost}`, `${review}${idsHtml(a, exp, c)}`);
    if (c.status === 'no_misalignments') {
      return `${head}<ol class="audit-steps">
        ${step(1, 'batch', 'Training batch', `${plural(batch, 'training image')}, labelled by ${judges || 'the judges'}. Every answer was right, so no edit was drafted.`, '')}
        ${record(2)}
      </ol>`;
    }
    return `${head}<ol class="audit-steps">
      ${step(1, 'batch', 'Training batch', `${batch ? `${plural(batch, 'training image')}, labelled by ${judges || 'the judges'}.` : pairs ? 'No batch of its own.' : 'Training batch.'} ${wrong === null ? (pairs ? 'The program went through the model’s first answers to the training images.' : c.status === 'stopped' ? 'The run stopped before the batch was scored.' : 'No count of wrong answers was stored.') : `<b>${esc(wrong)}</b> ${wrong === 1 ? 'image' : 'images'} got at least one answer that disagreed with the SME label${c.repeated_mistakes ? ` in all ${c.repeated_mistakes.readings} readings. The first reading alone had ${c.repeated_mistakes.wrong_once}` : ''}.${partly ? ' They come from the part of the batch that new rules are made from. The other images only check the drafts.' : ''}`}`, '')}
      ${pairs ? step(2, 'evidence', 'Evidence', 'Each pair has its hard cases: labeled training images on which the model was in doubt between the two.' + (kept ? ' The graph shows them.' : ''), '') : step(2, 'evidence', 'Evidence', exp.pool?.length && !stored ? c.status === 'stopped' ? 'The run stopped before it had tried out the drafts.' : 'No draft did well enough to be checked, so there is no evidence to look at.' : `${shown ? 'The program made the first draft to be checked from these labeled images. The judge had read them wrong again and again' : exp.pool?.length ? 'What the writer of the first draft to be checked had seen: images that were read wrong at that time. A rule kept since then may have put some of them right' : 'The wrong answers the edit had to fix'}${!exp.pool?.length && stored && typeof wrong === 'number' && stored < wrong ? `: the run kept ${stored} of the ${wrong} images as evidence${exp.max_anchors ? ` (at most ${esc(exp.max_anchors)} an iteration)` : ''}` : ''}. Open a picture for every judge's reasoning.`,
        `<div class="audit-anchors" data-audit-anchors><p class="hint">Loading the evidence…</p></div>
         ${aligned.length ? `<details class="audit-aligned"><summary>${a.icon('chevron')}${shown ? `${plural(aligned.length, 'image')} of the same draft that the judge read right` : `${plural(aligned.length, 'agreed example')} kept in view, so the edit would not break them`}</summary><div class="audit-aligned-body">${a.renderAnchorCards(aligned)}</div></details>` : ''}`)}
      ${c.status === 'stopped' && !(c.edit_summary || []).length
        ? step(3, 'edit', 'Edit', 'The run stopped before the drafter proposed an edit.', '')
        : failed && /failed structural validation/i.test(c.error || '')
        ? step(3, 'edit', 'Edit', esc(failed.long), '')
        : failed && !(c.edit_summary || []).length
        ? step(3, 'edit', 'Edit', esc(failed.long), '')
        : step(3, 'edit', 'Edit', `${pairs || byProgram(screens.at(-1)) ? 'The program itself, without a model,' : drafter} ${pairs ? `added ${esc(pairs)}` : `proposed ${plural(proposed, 'change')}`}${applied !== proposed ? `, ${applied} applied` : ''}${c.edit_clipped ? ' (clipped to the size limit)' : ''}.${thought ? ` It spent ${thought.toLocaleString('en-US')} tokens on reasoning.` : ''}`, (structureCheck(c) ? `<p class="hint">${esc(structureCheck(c))}</p>` : '') + draftsHtml(c, esc) + editHtml(a, c, after))}
      ${step(4, 'gate', 'Check on validation images', c.gate ? `<b class="audit-decision ${decisionCls}">${esc(decision)}</b> ${esc(a.DECIDED_BY[g.decided_by] || '')}.` : `<b class="audit-decision is-none">${c.status === 'stopped' ? 'Stopped' : 'No decision'}</b>`, gateHtml(a, exp, c))}
      ${step(5, 'effect', 'Effect on each judge', kept ? 'Validation scores of the policy before and after the edit.' : c.metrics?.test_candidate ? 'What the candidate scored, against the policy in force. The panel stayed on the policy before it.' : 'No candidate was scored.', effectHtml(a, exp, c, prev))}
      ${record(6)}
    </ol>`;
  }

  function effectBaseline(a, exp, c) {
    const test = c.metrics?.test || {};
    const scorers = a.runScorers([c]);
    if (!scorers.length) return '<p class="hint">No baseline scores were stored.</p>';
    return scoreTable(a, exp, test, null, scorers, 'Baseline validation scores');
  }

  // Kept, Not kept, Skipped, Failed or Stopped, in the words the lanes use.
  function outcomeChip(c) {
    if (c.status === 'accepted') return '<span class="ui-chip ui-chip--good">Kept</span>';
    if (c.status === 'stopped') return '<span class="ui-chip">Stopped</span>';
    if (c.gate?.decision) return '<span class="ui-chip ui-chip--risk">Not kept</span>';
    if (c.status === 'no_misalignments') return '<span class="ui-chip">Nothing to fix</span>';
    if (failure(c)) return `<span class="ui-chip ui-chip--risk">${c.status === 'failed' ? 'Failed' : 'Skipped'}</span>`;
    return `<span class="ui-chip">${String(c.status || '').replace(/_/g, ' ')}</span>`;
  }

  async function fillCase(a, c, token) {
    const caseHost = host.querySelector('.audit-case');
    if (!caseHost || c.k === 0) return;
    const anchorsHost = caseHost.querySelector('[data-audit-anchors]');
    if (anchorsHost) {
      const anchors = await a.fetchAnchors(c);
      if (token !== state.token) return;
      anchorsHost.innerHTML = a.renderAnchorCards(anchors);
    }
  }

  async function fillDiff(a, c, details) {
    const body = details.querySelector('.audit-diff-body');
    if (!body || details.dataset.loaded) return;
    details.dataset.loaded = '1';
    const proposal = c.proposal_id ? await a.fetchProposalDiffs(c.proposal_id) : null;
    if (proposal?.diffs?.length) { body.innerHTML = a.renderDiffBlocks(proposal.diffs); return; }
    // No proposal on this server: an accepted edit can be read from the two policy versions.
    const from = versionOf(c.generator_before);
    const to = c.status === 'accepted' ? (c.new_version || versionOf(c.generator_after)) : '';
    if (!from || !to || from === to) {
      body.innerHTML = `<p class="hint">The proposed text was not kept, and this site does not hold proposal <code>${a.esc(c.proposal_id || '')}</code>.</p>`;
      return;
    }
    const [before, after] = await Promise.all([a.fetchVersionBundle(from), a.fetchVersionBundle(to)]);
    const blocks = (c.edit_summary || []).map((e) => {
      const id = String(e.path || '').replace(/\.md$/, '');
      const b = before.texts?.[id] ?? '';
      const v = after.texts?.[id] ?? '';
      let lines = a.lineDiff(b || '', v || '');
      if (!b || !v) lines = lines.filter(([tag, line]) => !(tag === (b ? '+' : '-') && line === ''));
      const added = lines.filter(([tag]) => tag === '+').length;
      const removed = lines.filter(([tag]) => tag === '-').length;
      return a.diffBlock(`${a.changeChip(e.change)}${a.flowHtml(a.esc(a.policyName(from)), a.esc(a.policyName(to)))}<code>${a.esc(e.path)}</code>${a.diffStat(added, removed)}`,
        a.renderCompactDiff(lines), `How ${e.path} changed`);
    }).join('');
    body.innerHTML = blocks || '<p class="hint">No diff available.</p>';
  }

  // ---- render and events ----------------------------------------------------------------

  function render({ force = false } = {}) {
    const a = api();
    const exp = a?.run();
    const cycles = closed(exp);
    const ready = window.rushRunContext?.state === 'ready';
    if (!a || !exp || !cycles.length || !ready) {
      if (host.innerHTML) host.innerHTML = keptImages.innerHTML = '';
      state.sig = '';
      if (a) publishGrowth(a, null, []);
      return;
    }
    publishGrowth(a, exp, cycles);
    const selectedK = a.selectedK() ?? cycles[cycles.length - 1].k;
    const sig = JSON.stringify([exp.experiment_id, exp.status, exp.updated_at, cycles.length, selectedK]);
    if (!force && sig === state.sig) return;
    const sameRun = state.sig && JSON.parse(state.sig)[0] === exp.experiment_id;
    state.sig = sig;
    const token = ++state.token;
    const focused = host.contains(document.activeElement) ? document.activeElement : null;
    if (focused?.closest('.audit-gains') && sameRun) state.focusGain = focused.dataset.storyStep;
    const refocus = focused?.dataset.auditK !== undefined ? 'col' : '';
    const openDiff = sameRun && host.querySelector('[data-audit-diff]')?.open;
    const c = cycles.find((x) => x.k === selectedK) || cycles[cycles.length - 1];
    host.innerHTML = `${headHtml(a, exp, cycles)}${tradeHtml(a, exp, cycles)}${lanesHtml(a, exp, cycles, c.k)}<section class="audit-case" aria-label="Trail of the selected iteration">${caseHtml(a, exp, cycles, c)}</section>`;
    const track = host.querySelector('.audit-track');
    const current = host.querySelector('.audit-col[aria-pressed="true"]');
    if (track && current && track.parentElement.scrollWidth > track.parentElement.clientWidth) {
      // The labels stay put on the left, so the cycles scroll in the rest. Show the picked cycle
      // whole, with the one before it when both fit, never half hidden under the labels.
      const lanes = track.parentElement;
      const visible = lanes.clientWidth - track.offsetLeft;
      const width = current.offsetWidth;
      lanes.scrollLeft = Math.max(0, current.offsetLeft - (visible >= 2 * width ? width : 0));
    }
    if (refocus && current) current.focus({ preventScroll: true });
    drawChart();
    drawTrade();
    fillCase(a, c, token);
    let shown;
    const showImages = () => {
      const html = token === state.token ? imagesHtml(a, exp, cycles, c.k) : shown;
      if (html !== shown) keptImages.innerHTML = shown = html;
    };
    showImages();
    fillSizes(a, token).then(showImages); // The names of the rules come with the sizes, on a slow line after the images.
    window.rushChangeImages.load(exp, showImages);
    const details = host.querySelector('[data-audit-diff]');
    if (details) {
      details.addEventListener('toggle', () => { if (details.open) fillDiff(a, c, details); });
      if (openDiff) details.open = true;
    }
  }

  // Tells the graph what each kept cycle changed, so it can ring those guidelines.
  function publishGrowth(a, exp, cycles) {
    const sig = exp ? JSON.stringify([exp.experiment_id, exp.updated_at, cycles.length]) : '';
    if (sig === state.growthSig) return;
    state.growthSig = sig;
    const map = new Map();
    cycles.forEach((c, i) => {
      if (c.k === 0 || c.status !== 'accepted' || !c.new_version) return;
      const entry = { added: new Set(), edited: new Set(), removed: [], k: c.k, run: exp.run_number, version: c.new_version, area: exp.area || '', from: a.versionInForceAfter(i ? cycles[i - 1].k : 0) };
      (c.edit_summary || []).forEach((e) => {
        const id = String(e.path || '').replace(/\.md$/, '');
        if (e.change === 'added') entry.added.add(id);
        else if (e.change === 'modified') entry.edited.add(id);
        else if (e.change === 'removed') entry.removed.push(id);
      });
      map.set(c.new_version, entry);
    });
    // The versions this run went through, so Play and a guideline's history follow the run.
    const versions = exp ? [a.versionInForceAfter(-1), ...cycles.filter((c) => c.k > 0 && c.status === 'accepted' && c.new_version).map((c) => c.new_version)] : [];
    const lineage = exp ? { area: exp.area || '', run: exp.run_number, versions: [...new Set(versions)] } : null;
    window.rushPolicyGraph?.setGrowth?.(map, lineage);
  }

  // The cycles of the selected run that touched one guideline, for the graph's details panel.
  function touches(id) {
    const exp = api()?.run();
    if (!exp || window.rushRunContext?.state !== 'ready') return [];
    const file = `${id}.md`;
    return closed(exp).filter((c) => c.k > 0 && (c.edit_summary || []).some((e) => e.path === file)).map((c) => ({
      k: c.k,
      change: (c.edit_summary || []).find((e) => e.path === file).change,
      status: c.status,
      kept: c.status === 'accepted',
      version: c.status === 'accepted' ? c.new_version : '',
      run: exp.run_number
    }));
  }

  // Opens the audit trail at one cycle, from anywhere in the lab.
  function open(k) {
    const a = api();
    if (!a) return;
    window.rushLab?.open('history', {scroll:false});
    const timeline = document.getElementById('runTimeline');
    if (timeline) timeline.open = true;
    a.select(k);
    requestAnimationFrame(() => (keptImages.querySelector('.is-current') || host).scrollIntoView({block:'start'}));
  }

  function download(name, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  host.addEventListener('click', (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const a = api();
    if (!target || !a) return;
    const col = target.closest('[data-audit-k]');
    if (col) { a.select(Number(col.dataset.auditK)); return; }
    // A point, or a step in the story beside the plot, picks that cycle; the story's last button
    // opens the cycle's trail below.
    const point = target.closest('[data-trade-k]');
    if (point) { state.previewK = null; a.select(Number(point.dataset.tradeK)); return; }
    const stepBtn = target.closest('[data-story-step]');
    if (stepBtn && stepBtn.dataset.storyStep !== '') { state.previewK = null; a.select(Number(stepBtn.dataset.storyStep)); return; }
    const openBtn = target.closest('[data-story-open]');
    if (openBtn) {
      a.select(Number(openBtn.dataset.storyOpen));
      host.querySelector('.audit-case')?.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
      return;
    }
    const seg = target.closest('[data-trade-who]');
    if (seg) { state.tradeWho = seg.dataset.tradeWho; host.querySelectorAll('[data-trade-who]').forEach((b) => b.setAttribute('aria-pressed', String(b === seg))); drawTrade(); return; }
    const graph = target.closest('[data-audit-graph]');
    if (graph) { a.showVersion(graph.dataset.auditGraph); return; }
    const node = target.closest('[data-audit-node]');
    if (node) { openNode(a, node.dataset.auditNode, node.dataset.version); return; }
    const save = target.closest('[data-audit-download]');
    if (save) {
      const exp = a.run();
      if (!exp) return;
      if (save.dataset.auditDownload === 'run') {
        download(`rush-${exp.experiment_id}.json`, { source: `/api/experiments/${exp.experiment_id}`, saved_at: new Date().toISOString(), experiment: exp });
      } else {
        const c = (exp.cycles || []).find((x) => String(x.k) === save.dataset.k);
        if (!c) return;
        const keys = ['experiment_id', 'run_number', 'area', 'seed', 'base_version', 'judge_models', 'drafter_model', 'gate_mode', 'gate_model', 'epsilon',
          'gate_objective', 'gate_recall_tol', 'gate_fpr_tol', 'gate_min_items', 'gate_flip_alpha',
          'gate_reask', 'gate_reask_original_groups', 'gate_basis', 'split_plan', 'batch_size', 'batch_size_for', 'draft_attempts',
          'max_aligned_anchors', 'drafter_context', 'single_rule', 'drafter_images', 'label_cache', 'batch_n', 'test_n', 'max_anchors', 'max_changes', 'strategy'];
        const run = Object.fromEntries(keys.filter((k) => exp[k] !== undefined).map((k) => [k, exp[k]]));
        download(`rush-${exp.experiment_id}-k${c.k}.json`, { source: `/api/experiments/${exp.experiment_id}`, saved_at: new Date().toISOString(), run, cycle: c });
      }
    }
  });

  host.addEventListener('change', (event) => {
    const select = event.target instanceof Element ? event.target.closest('[data-trade-tol]') : null;
    if (!select) return;
    state.tradeTol = Number(select.value) || 0;
    drawTrade();
  });
  // The story beside the plot follows the pointer or the keyboard focus over a point.
  host.addEventListener('pointerover', (event) => {
    if (event.pointerType === 'touch') return; // a tap picks the cycle instead
    const point = event.target instanceof Element ? event.target.closest('[data-trade-k]') : null;
    if (point) previewStory(point);
  });
  host.addEventListener('pointerout', (event) => {
    const point = event.target instanceof Element ? event.target.closest('[data-trade-k]') : null;
    if (point && !point.contains(event.relatedTarget)) previewStory(null);
  });
  host.addEventListener('focusin', (event) => {
    const point = event.target instanceof Element ? event.target.closest('[data-trade-k]') : null;
    if (point) previewStory(point);
  });
  host.addEventListener('focusout', (event) => {
    const point = event.target instanceof Element ? event.target.closest('[data-trade-k]') : null;
    if (point) previewStory(null);
  });

  // Arrow keys move along the cycles, as in a tab list.
  host.addEventListener('keydown', (event) => {
    const point = event.target instanceof Element ? event.target.closest('[data-trade-k]') : null;
    if (point && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      state.focusPoint = { k: point.dataset.tradeK, kind: point.dataset.tradeKind };
      api()?.select(Number(point.dataset.tradeK));
      return;
    }
    const col = event.target instanceof Element ? event.target.closest('[data-audit-k]') : null;
    if (!col || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    const cols = [...host.querySelectorAll('[data-audit-k]')];
    const at = cols.indexOf(col);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? cols.length - 1
      : Math.min(cols.length - 1, Math.max(0, at + (event.key === 'ArrowRight' ? 1 : -1)));
    event.preventDefault();
    cols[next].focus();
    api()?.select(Number(cols[next].dataset.auditK));
  });

  // Opens one guideline at a version: the graph loads the version first, then selects the node.
  function openNode(a, id, version) {
    const graph = window.rushPolicyGraph;
    if (graph?.version === version && window.rushOpenPolicyNode?.(id)) return;
    const done = () => {
      if (window.rushPolicyGraph?.version !== version) return;
      window.removeEventListener('rush-policy-graph-changed', done);
      window.rushOpenPolicyNode?.(id);
    };
    window.addEventListener('rush-policy-graph-changed', done);
    window.setTimeout(() => window.removeEventListener('rush-policy-graph-changed', done), 8000);
    a.showVersion(version);
  }

  window.addEventListener('rush-audit-refresh', () => render());
  window.addEventListener('rush-run-changed', () => render());
  if ('ResizeObserver' in window) {
    state.resize = new ResizeObserver(() => { if (host.offsetWidth) { drawChart(); drawTrade(); } });
    state.resize.observe(host);
  }
  // The plot in another part of the page: the Run page's learning curve shows it by default
  // Clicking a point picks that cycle everywhere
  // (Prompt lab graph, Audit); the story's "Open" button calls onPick, so the Run page can open its row.
  function mountTrade(root, { onPick, onSeriesChange, opens = 'its iteration', thing = 'edit', whole = 'policy', source, tell } = {}) {
    const ctx = { root, st: { tradeWho: 'system', tradeTol: 0.03, focusPoint: null, previewK: null }, idp: root.id || 'trade', opens, thing, whole, source, tell };
    const pick = (k) => { ctx.st.previewK = null; apiOf(ctx)?.select(k); };
    const pointOf = (event) => (event.target instanceof Element ? event.target.closest('[data-trade-k]') : null);
    root.addEventListener('click', (event) => {
      const target = event.target instanceof Element ? event.target : null;
      const a = apiOf(ctx);
      if (!target || !a) return;
      const point = target.closest('[data-trade-k]');
      if (point) { pick(Number(point.dataset.tradeK)); return; }
      const stepBtn = target.closest('[data-story-step]');
      if (stepBtn && stepBtn.dataset.storyStep !== '') { pick(Number(stepBtn.dataset.storyStep)); return; }
      const openBtn = target.closest('[data-story-open]');
      if (openBtn) { pick(Number(openBtn.dataset.storyOpen)); onPick?.(Number(openBtn.dataset.storyOpen)); return; }
      const seg = target.closest('[data-trade-who]');
      if (seg) {
        ctx.st.tradeWho = seg.dataset.tradeWho;
        root.querySelectorAll('[data-trade-who]').forEach((b) => b.setAttribute('aria-pressed', String(b === seg)));
        drawTrade(ctx);
        onSeriesChange?.();
      }
    });
    root.addEventListener('change', (event) => {
      const select = event.target instanceof Element ? event.target.closest('[data-trade-tol]') : null;
      if (!select) return;
      ctx.st.tradeTol = Number(select.value) || 0;
      drawTrade(ctx);
    });
    root.addEventListener('pointerover', (event) => { if (event.pointerType !== 'touch' && pointOf(event)) previewStory(pointOf(event), ctx); });
    root.addEventListener('pointerout', (event) => {
      const point = pointOf(event);
      if (point && !point.contains(event.relatedTarget)) previewStory(null, ctx);
    });
    root.addEventListener('focusin', (event) => { if (pointOf(event)) previewStory(pointOf(event), ctx); });
    root.addEventListener('focusout', (event) => { if (pointOf(event)) previewStory(null, ctx); });
    root.addEventListener('keydown', (event) => {
      const point = pointOf(event);
      if (!point || (event.key !== 'Enter' && event.key !== ' ')) return;
      event.preventDefault();
      ctx.st.focusPoint = { k: point.dataset.tradeK, kind: point.dataset.tradeKind };
      pick(Number(point.dataset.tradeK));
    });
    return {
      // Returns false when the run has no recall and false positive scores to plot.
      render() {
        const a = apiOf(ctx);
        const exp = a?.run();
        if (!a || !exp) { root.innerHTML = ''; return false; }
        const cycles = closed(exp);
        const html = tradeHtml(a, exp, cycles, ctx);
        const focused = document.activeElement;
        if (root.contains(focused) && focused.closest('.audit-gains')) ctx.st.focusGain = focused.dataset.storyStep;
        root.innerHTML = html;
        if (!html) return false;
        drawTrade(ctx);
        return root.querySelector('.audit-trade-svg')?.innerHTML !== '';
      },
      draw: () => drawTrade(ctx),
      // The plotted points, for the data table under the chart.
      rows() {
        const a = apiOf(ctx);
        const exp = a?.run();
        if (!a || !exp) return null;
        const { steps, tries, cls } = tradeData(a, exp, closed(exp), ctx.st.tradeWho);
        return { steps, tries, cls, who: ctx.st.tradeWho };
      }
    };
  }

  window.rushAudit = { render: () => render({ force: true }), open, touches, ruleWords, flipsKv, reaskKv, movedWords, trainingWords, mountTrade };
  window.dispatchEvent(new CustomEvent('rush-audit-ready'));
  render();
})();
