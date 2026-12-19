// Binary classification for the Prompt Lab sandbox. Each row groups synthetic
// examples with identical Boolean features. Counts are training support only.
const RushDecisionTree = (() => {
  const minimum = 2;
  function totals(rows) {
    const count = rows.reduce((sum, row) => sum + row.count, 0);
    const positive = rows.reduce((sum, row) => sum + row.positive, 0);
    const p = positive / count;
    return { count, positive, impurity: 2 * p * (1 - p) };
  }

  function fit(rows, maxDepth = 2) {
    const width = rows[0]?.answers.length;
    if (!width || ![1, 2].includes(maxDepth) || rows.some(row =>
      row.answers.length !== width || row.answers.some(answer => typeof answer !== 'boolean') ||
      !Number.isInteger(row.count) || row.count < 1 || !Number.isInteger(row.positive) ||
      row.positive < 0 || row.positive > row.count)) {
      throw new Error('Expected complete binary training groups and a depth of one or two.');
    }

    function split(group, depth) {
      const node = totals(group);
      let best = null;
      if (depth < maxDepth && node.impurity > 0) {
        for (let feature = 0; feature < width; feature++) {
          const yes = group.filter(row => row.answers[feature]);
          const no = group.filter(row => !row.answers[feature]);
          if (!yes.length || !no.length) continue;
          const a = totals(yes);
          const b = totals(no);
          if (Math.min(a.count, b.count) < minimum) continue;
          const gain = node.impurity - (a.count * a.impurity + b.count * b.impurity) / node.count;
          // Stable feature order breaks exact or floating-point ties.
          if (gain > (best?.gain ?? 0) + 1e-12) best = { feature, gain, yes, no };
        }
      }
      if (best) {
        return { ...node, feature: best.feature, gain: best.gain,
          yes: split(best.yes, depth + 1), no: split(best.no, depth + 1) };
      }
      // An explicit abstention rule, stricter than majority vote.
      const unanimous = node.positive === 0 || node.positive === node.count;
      return { ...node, decision: unanimous && node.count >= minimum ? node.positive > 0 : null };
    }

    return split(rows, 0);
  }

  function trace(tree, answers) {
    const steps = [];
    let node = tree;
    while (node.feature !== undefined) {
      const answer = answers[node.feature];
      steps.push({ feature: node.feature, answer });
      if (typeof answer !== 'boolean') return { steps, decision: null, leaf: null };
      node = answer ? node.yes : node.no;
    }
    return { steps, decision: node.decision, leaf: node };
  }

  return { fit, trace, minimum };
})();

if (typeof module !== 'undefined') module.exports = RushDecisionTree;
