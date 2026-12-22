// Descriptive training diagnostics only. They never flow into ranking, scoring or the gate.
(() => {
  'use strict';
  const valid = c => Number.isFinite(c) && c >= 0 && c <= 1;
  function stats(votes, gold) {
    const n = votes.length, counts = new Map();
    let sum = 0, signed = 0, correct = 0, complete = n > 0 && gold != null;
    for (const v of votes) {
      const right = v.label === gold;
      if (right) correct++;
      if (v.label == null || v.label === '' || !valid(v.confidence)) complete = false;
      else {
        sum += v.confidence;
        signed += right ? v.confidence : -v.confidence;
      }
      if (v.label != null && v.label !== '') counts.set(v.label, (counts.get(v.label) || 0) + 1);
    }
    const top = Math.max(0, ...counts.values());
    return {n, correct, top, consensus:n ? top/n : null,
      difficulty:complete ? 50 * (1 - signed/n) : null, confidence:complete ? sum/n : null};
  }

  function paired(before, after, gold) {
    const original = new Map(before.map(v=>[v.model, v.label]));
    const models = new Set(after.map(v=>v.model));
    if (!after.length || original.size!==before.length || models.size!==after.length ||
      after.some(v=>v.label==null || !v.model || original.get(v.model)==null)) return null;
    let fixed = 0, lost = 0;
    for (const v of after) {
      const was = original.get(v.model)===gold;
      if (was && v.label!==gold) lost++;
      if (!was && v.label===gold) fixed++;
    }
    const prior = before.filter(v=>models.has(v.model));
    const majorityRight = votes => Number(stats(votes,gold).correct > votes.length/2);
    return {fixed, lost, net:fixed-lost, impact:fixed+lost, n:after.length,
      panel:majorityRight(after)-majorityRight(prior)};
  }

  const keys = {
    difficulty:'Hardest first', consensus:'Least agreement', confidence:'Lowest confidence',
    impact:'Most answers changed in correctness', net:'Most fixes, net', harm:'Most losses, net',
    panel:'Panel gains first', reverse:'Panel losses first', id:'Original order'
  };
  function order(rows, key) {
    const prop = {harm:'net', reverse:'panel'}[key] || key;
    const direction = ['id','confidence','consensus','harm','reverse'].includes(key) ? 1 : -1;
    return rows.slice().sort((a,b)=>{
      const x=a[prop], y=b[prop];
      if (Number.isFinite(x)!==Number.isFinite(y)) return Number.isFinite(x)?-1:1;
      return direction*(x-y) || a.id-b.id;
    });
  }
  const explanation = 'Difficulty runs from 0 to 100. Give each correct vote its confidence and each wrong vote its negative confidence. The score is 50 × (1 − the average signed confidence). A confident mistake ranks above a hesitant answer. Agreement counts the largest group choosing the same label. Confidence is self-reported. These scores do not change any labels or training weights.';
  window.rushTrace = {stats, paired, order, keys, explanation};
})();
