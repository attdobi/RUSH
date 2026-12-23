// Inputs and plot coordinates are fractions. Editors and labels show percentages.
const RushRateAxes = (() => {
  const clean = n => Number(n.toFixed(12));
  const percent = n => (100 * n).toFixed(10).replace(/\.?0+$/, '');

  function parse(low, high) {
    const values = [low, high].map(s => s.trim().replace(',', '.'));
    if (values.every(s => s === '')) return null;
    if (values.some(s => !/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(s))) {
      throw new Error('Enter both limits or leave both blank for Auto.');
    }
    const [min, max] = values.map(s => Number(s) / 100);
    if (!(0 <= min && min < max && max <= 1)) {
      throw new Error('Use 0 to 100%, with the minimum below the maximum.');
    }
    if (max - min < 1e-8 - 1e-14) throw new Error('Use a span of at least 0.000001 percentage points.');
    return { min: clean(min), max: clean(max) };
  }

  // Keep distinct readings distinct in the story and table, even at sub-point scales.
  function digits(...values) {
    const sorted = [...new Set(values.filter(Number.isFinite).map(clean))].sort((a, b) => a - b);
    let d = sorted.some(n => n !== 0 && Math.abs(n) < .01) ? 2 : 1;
    sorted.forEach((n, i) => {
      // A recall near 100% has an equally small missed rate near zero.
      const gap = Math.min(i ? n - sorted[i - 1] : Infinity, Math.abs(n) || Infinity, Math.abs(1 - n) || Infinity);
      d = Math.max(d, Math.ceil(-Math.log10(gap * 100) - 1e-9));
    });
    return Math.min(d, 8);
  }

  function fit(values, count) {
    const data = values.filter(Number.isFinite);
    if (!data.length) return { min: 0, max: 1 };
    const lo = Math.min(...data), hi = Math.max(...data);
    // Constant data still needs a nonzero window. Keep real zero and 100% at the edge.
    const pad = hi - lo > 1e-12 ? Math.max((hi - lo) * .12, 1e-8)
      : Math.max(1e-8, Math.min(.01, (Math.min(lo, 1 - hi) || 1) * .25));
    const left = Math.max(0, lo - pad), right = Math.min(1, hi + pad);
    const rough = (right - left) / count;
    const power = 10 ** Math.floor(Math.log10(rough));
    const step = power * [1, 2, 2.5, 5, 10].find(n => n * power >= rough * (1 - 1e-10));
    return {
      min: clean(Math.max(0, Math.floor(left / step + 1e-9) * step)),
      max: clean(Math.min(1, Math.ceil(right / step - 1e-9) * step))
    };
  }

  function scale(values, manual, count) {
    const { min, max } = manual || fit(values, count);
    // Choose the simplest evenly spaced labels that fit, always including both ends.
    let ticks, score = Infinity;
    for (let n = count; n >= 1; n--) {
      const points = Array.from({ length: n + 1 }, (_, i) => clean(min + (max - min) * i / n));
      const decimals = Math.max(...points.map(v => (percent(v).split('.')[1] || '').length));
      const cost = decimals + (count - n) * .4 + (n === 1 && count > 1 ? 2 : 0);
      if (cost < score) { score = cost; ticks = points; }
    }
    const precision = Math.max(...ticks.map(v => (percent(v).split('.')[1] || '').length));
    const labels = ticks.map(v => (v * 100).toFixed(precision) + '%');
    return { min, max, ticks, labels, contains: n => clean(n) >= min && clean(n) <= max,
      fraction: n => (clean(n) - min) / (max - min) };
  }
  return { parse, percent, digits, scale };
})();
if (typeof module !== 'undefined') module.exports = RushRateAxes;
