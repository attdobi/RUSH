// Offline rebuild: node scripts/build_training_impact.cjs local-notes/tree-20261221
// Prints counts only. Confidence is measured before any draft on this batch.
'use strict';
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const web = join(__dirname, '..', 'web');
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const window = {};
runInNewContext(readFileSync(join(web, 'trace-metrics.js'), 'utf8'), {window});
const {stats, paired} = window.rushTrace;
const studies = {
  genai: {run: 21, area: 'Generative_AI', file: 'cold-expanded.json', labels: ['gen_ai', 'not_gen_ai']},
  mnist: {run: 15, area: 'MNIST_Digits', file: 'digit-expanded.json', labels: [...'0123456789']}
};

function check(ok, message) {
  // Never include a private record in a failure message.
  if (!ok) throw new Error(message);
}

function bucket(score) {
  check(Number.isFinite(score) && score >= 0 && score <= 100, 'Missing or invalid difficulty');
  return score < 25 ? 0 : score < 50 ? 1 : 2;
}

const empty = () => ({n: 0, shown: 0, correct: 0, fixed: 0, lost: 0});
const bins = () => [empty(), empty(), empty()];
function add(total, part) {
  for (const key of Object.keys(total)) total[key] += part[key];
  return total;
}

function summarize(demo, trace, study) {
  const {run, area, labels} = studies[demo];
  check(trace.schema === 1 && trace.demo === demo && trace.run === run && study.run_number === run &&
    study.area === area && study.experiment_id && trace.experiment_id === study.experiment_id &&
    study.status === 'completed' && study.train_batch === 40 && study.steps.length === 5,
  'Training report and trace must match the completed run');
  const models = new Set(study.models);
  check(models.size === 3 && study.models.length === 3, 'Expected three judges');
  const valid = votes => Array.isArray(votes) && votes.length === 3 && new Set(votes.map(v => v.model)).size === 3 &&
    votes.every(v => models.has(v.model) && labels.includes(v.label));
  check(trace.images.length === 200 && new Set(trace.images.map(i => i.id)).size === 200,
    'Expected 200 unique training images');
  const result = {run, all: bins(), steps: [], at25: 0, at50: 0};
  for (const [index, step] of study.steps.entries()) {
    const iteration = index + 1;
    const first = step.screens.find(s => s.attempt === 1);
    check(step.iteration === iteration && first && first.text, 'Missing scored first draft');
    const pass = study.passes.find(p => p.run_id === first.run_id);
    check(pass && pass.iteration === iteration && pass.role === 'Training with draft 1' &&
      pass.images === study.train_batch && pass.errors === 0, 'Missing complete training pass');
    const groups = bins();
    for (const image of trace.images.filter(i => i.iteration === iteration)) {
      const draft = image.attempts.find(a => a.attempt === 1);
      check(Number.isInteger(image.id) && Math.ceil(image.id / study.train_batch) === iteration &&
        typeof image.shown === 'boolean' && labels.includes(image.gold) && draft && draft.rule === first.text &&
        image.attempts.filter(a => a.attempt === 1).length === 1 && valid(image.before) && valid(draft.after),
      'Invalid training example, first draft or judge panel');
      const {difficulty, correct} = stats(image.before, image.gold);
      const group = groups[bucket(difficulty)];
      // The panel field uses a strict majority. A three-way tie is not correct.
      const delta = paired(image.before, draft.after, image.gold).panel;
      group.n++;
      group.shown += Number(image.shown);
      group.correct += Number(correct >= 2);
      group.fixed += Number(delta === 1);
      group.lost += Number(delta === -1);
      result.at25 += Number(difficulty === 25);
      result.at50 += Number(difficulty === 50);
    }
    const t = groups.reduce(add, empty());
    const prior = first.baseline.find(r => r.model === 'panel');
    const after = first.rows.find(r => r.model === 'panel');
    check(t.n === pass.images && t.shown === step.anchors.images && t.correct === prior.correct &&
      t.fixed === first.fixed && t.lost === first.newly_wrong && t.fixed === after.fixed && t.lost === after.lost &&
      t.correct + t.fixed - t.lost === after.correct, 'Training counts differ from the first draft screen');
    groups.forEach((group, b) => add(result.all[b], group));
    result.steps.push({iteration, bins: groups});
  }
  // Compare coverage retrospectively. Break exact confidence ties in original training order.
  const ranked = trace.images.map(image => {
    const {correct,confidence,top} = stats(image.before,image.gold);
    return {miss:correct<2, unanimous:top===3, id:image.id, confidence, shown:image.shown};
  }).sort((a,b)=>a.confidence-b.confidence || a.id-b.id);
  const errors = ranked.filter(r=>r.miss);
  result.coverage = {
    misses:errors.length,
    unanimous:errors.filter(r=>r.unanimous).length,
    lowest20:ranked.slice(0,20).filter(r=>r.miss).length,
    shownErrors:errors.filter(r=>r.shown).length,
  };
  return result;
}

function build(directory) {
  const report = {schema: 'rush.training-impact/1'};
  for (const [demo, study] of Object.entries(studies)) {
    const trace = read(join(directory, `kg-images-${demo}.json`));
    report[demo] = summarize(demo, trace, read(join(web, study.file)));
  }
  return report;
}

module.exports = {bucket, summarize, build};
if (require.main === module) console.log(JSON.stringify(build(process.argv[2]), null, 2));
