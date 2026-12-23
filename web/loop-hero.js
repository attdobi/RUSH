// RUSH loop hero. An illustrative, self-contained animation of the policy
// learning loop: judges vote, experts verify the label, a rule is refined, the
// impact is checked, and the policy graph gains (or does not gain) a version.
// The four stage names match the walkthrough tabs in about.js. Keep them in step.
// No dependencies and no data: every lap is scripted. Mounts into any element
// carrying [data-loop-hero]; fires a bubbling "loopstation" event with
// {detail: {index}} when a stage button is pressed.
(() => {
  const NS = 'http://www.w3.org/2000/svg';
  const CX = 340, CY = 260, R = 188;
  const TRAVEL = 1500, DWELL = 1100;

  const STATIONS = [
    { title: 'Compare votes', corner: 'nw', tone: 'violet' },
    { title: 'Verify the label', corner: 'ne', tone: 'gold' },
    { title: 'Refine the rule', corner: 'se', tone: 'mint' },
    { title: 'Check the impact', corner: 'sw', tone: 'coral' }
  ];
  // Clockwise from the upper left. Angles in degrees, SVG orientation.
  const stationAngle = i => -135 + 90 * i;

  const NOTES = {
    accept: ['Panel splits 2 to 1', 'Reference label holds', 'One clause proposed', 'Passes, new version'],
    skip: ['Panel splits 2 to 1', 'Reference label holds', 'One clause proposed', 'No gain, edit skipped'],
    relabel: ['Panel outvotes label', 'Label corrected', 'No rule change', 'Rerun on fixed labels']
  };
  const VOTES = { accept: 'aab', skip: 'aba', relabel: 'aaa' };
  const LAPS = [
    { kind: 'accept', node: 'g1' },
    { kind: 'skip', node: 'g2' },
    { kind: 'accept', node: 'g3' },
    { kind: 'relabel' },
    { kind: 'accept', node: 'g2' },
    { kind: 'accept', node: 'g4' }
  ];

  // Policy graph, in units relative to the ring centre.
  const BASE = [
    { id: 'root', x: 0, y: -8, r: 10, tone: 'ink' },
    { id: 'a', x: -66, y: -60, r: 6.5, tone: 'mint', parent: 'root' },
    { id: 'b', x: 62, y: -66, r: 6.5, tone: 'mint', parent: 'root' },
    { id: 'c', x: -92, y: 18, r: 6.5, tone: 'gold', parent: 'root' },
    { id: 'd', x: 86, y: 10, r: 6.5, tone: 'violet', parent: 'root' },
    { id: 'e', x: -12, y: 64, r: 6.5, tone: 'mint', parent: 'root' }
  ];
  const GROWTH = [
    { id: 'g1', x: -32, y: -116, r: 5.5, tone: 'mint', parent: 'a' },
    { id: 'g2', x: 122, y: -40, r: 5.5, tone: 'mint', parent: 'b' },
    { id: 'g3', x: -124, y: 72, r: 5.5, tone: 'gold', parent: 'c' },
    { id: 'g4', x: 58, y: 80, r: 5.5, tone: 'violet', parent: 'd' }
  ];
  const CROSS = [['a', 'b'], ['c', 'e'], ['d', 'e'], ['a', 'c']];

  const svgEl = (name, attrs, parent) => {
    const node = document.createElementNS(NS, name);
    for (const key in attrs) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  };
  const polar = (deg, radius = R) => {
    const rad = deg * Math.PI / 180;
    return [CX + radius * Math.cos(rad), CY + radius * Math.sin(rad)];
  };
  const ease = p => p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
  const easeSpeed = p => p < .5 ? 12 * p * p : 12 * (1 - p) * (1 - p);

  function build(host) {
    host.classList.add('loop-hero');
    host.innerHTML = `
      <div class="lh-stage">
        <svg class="lh-svg" viewBox="0 0 680 520" aria-hidden="true" focusable="false"></svg>
        <div class="lh-core" aria-hidden="true"><span>Policy graph</span><strong class="lh-version">no rules</strong></div>
        <div class="lh-stations" role="group" aria-label="Stages of the loop">
          ${STATIONS.map((s, i) => `
            <button type="button" class="lh-station lh-${s.corner} lh-tone-${s.tone}" data-station="${i}" aria-label="Step ${i + 1}: ${s.title}">
              <span class="lh-num" aria-hidden="true">0${i + 1}</span>
              <span class="lh-title" aria-hidden="true">${s.title}</span>
              <span class="lh-note" aria-hidden="true"><i class="lh-votes"><b data-vote="a"></b><b data-vote="a"></b><b data-vote="b"></b></i><span>${NOTES.accept[i]}</span></span>
            </button>`).join('')}
        </div>
      </div>
      <figcaption class="lh-caption">Illustration of one iteration after another. Some edits pass the gate, some are skipped, and sometimes the label is what changes.</figcaption>`;

    const svg = host.querySelector('.lh-svg');
    const defs = svgEl('defs', {}, svg);
    const glow = svgEl('filter', { id: 'lhGlow', x: '-80%', y: '-80%', width: '260%', height: '260%' }, defs);
    svgEl('feGaussianBlur', { stdDeviation: '5', result: 'blur' }, glow);
    const merge = svgEl('feMerge', {}, glow);
    svgEl('feMergeNode', { in: 'blur' }, merge);
    svgEl('feMergeNode', { in: 'SourceGraphic' }, merge);
    const core = svgEl('radialGradient', { id: 'lhCore' }, defs);
    svgEl('stop', { offset: '0', 'stop-color': 'var(--lh-mint)', 'stop-opacity': '.22' }, core);
    svgEl('stop', { offset: '1', 'stop-color': 'var(--lh-mint)', 'stop-opacity': '0' }, core);

    // Backdrop: a quiet instrument dial.
    const back = svgEl('g', { class: 'lh-back' }, svg);
    let seed = 7;
    const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let i = 0; i < 34; i++) {
      svgEl('circle', { class: 'lh-star', cx: (rand() * 680).toFixed(1), cy: (rand() * 520).toFixed(1), r: (rand() * 1.1 + .4).toFixed(2), opacity: (rand() * .5 + .15).toFixed(2) }, back);
    }
    svgEl('circle', { class: 'lh-coreglow', cx: CX, cy: CY, r: 160, fill: 'url(#lhCore)' }, back);
    svgEl('circle', { class: 'lh-guide', cx: CX, cy: CY, r: 226 }, back);
    svgEl('circle', { class: 'lh-guide lh-guide--inner', cx: CX, cy: CY, r: 150 }, back);
    for (let deg = 0; deg < 360; deg += 6) {
      const long = deg % 30 === 0;
      const [x1, y1] = polar(deg, R + 7);
      const [x2, y2] = polar(deg, R + (long ? 15 : 11));
      svgEl('line', { class: 'lh-tick', x1: x1.toFixed(1), y1: y1.toFixed(1), x2: x2.toFixed(1), y2: y2.toFixed(1), opacity: long ? .7 : .35 }, back);
    }
    svgEl('circle', { class: 'lh-ring', cx: CX, cy: CY, r: R }, svg);

    // Policy graph.
    const byId = {};
    [...BASE, ...GROWTH].forEach(n => { byId[n.id] = n; });
    const edges = svgEl('g', { class: 'lh-edges' }, svg);
    const nodes = svgEl('g', { class: 'lh-nodes' }, svg);
    const pulses = svgEl('g', { class: 'lh-pulses' }, svg);
    const line = (from, to, cls) => svgEl('line', {
      class: cls, x1: CX + from.x, y1: CY + from.y, x2: CX + to.x, y2: CY + to.y
    }, edges);
    CROSS.forEach(([p, q]) => line(byId[p], byId[q], 'lh-edge lh-edge--cross'));
    const growth = {};
    [...BASE, ...GROWTH].forEach(n => {
      const grown = n.id.startsWith('g');
      const edge = n.parent ? line(byId[n.parent], n, 'lh-edge') : null;
      const dot = svgEl('circle', { class: `lh-node lh-tone-${n.tone}`, cx: CX + n.x, cy: CY + n.y, r: n.r }, nodes);
      if (n.id === 'root') dot.classList.add('lh-node--root');
      if (grown) {
        growth[n.id] = { dot, edge, node: n };
        dot.dataset.state = edge.dataset.state = 'hidden';
      }
    });

    // Stations, trail and comet.
    const stationDots = STATIONS.map((s, i) => {
      const [x, y] = polar(stationAngle(i));
      const g = svgEl('g', { class: `lh-stop lh-tone-${s.tone}` }, svg);
      svgEl('circle', { class: 'lh-stop-ping', cx: x, cy: y, r: 13 }, g);
      svgEl('circle', { class: 'lh-stop-disc', cx: x, cy: y, r: 13 }, g);
      svgEl('circle', { class: 'lh-stop-dot', cx: x, cy: y, r: 4 }, g);
      return g;
    });
    const orbit = svgEl('g', { class: 'lh-orbit' }, svg);
    const trail = svgEl('g', { class: 'lh-trail' }, orbit);
    const SEGMENTS = 26, SPAN = 62;
    for (let k = 0; k < SEGMENTS; k++) {
      const a0 = -(k + 1) * SPAN / SEGMENTS, a1 = -k * SPAN / SEGMENTS + .4;
      const [x0, y0] = polar(a0), [x1, y1] = polar(a1);
      svgEl('path', {
        d: `M${x0.toFixed(2)} ${y0.toFixed(2)}A${R} ${R} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`,
        opacity: Math.pow(1 - k / SEGMENTS, 2).toFixed(3)
      }, trail);
    }
    const [hx, hy] = polar(0);
    svgEl('circle', { class: 'lh-comet-halo', cx: hx, cy: hy, r: 11 }, orbit);
    svgEl('circle', { class: 'lh-comet', cx: hx, cy: hy, r: 5, filter: 'url(#lhGlow)' }, orbit);

    return {
      svg, pulses, growth, stationDots, orbit, trail,
      buttons: [...host.querySelectorAll('.lh-station')],
      version: host.querySelector('.lh-version'),
      coreBox: host.querySelector('.lh-core')
    };
  }

  function mount(host) {
    if (!host || host.dataset.loopHeroReady) return;
    host.dataset.loopHeroReady = 'true';
    const ui = build(host);
    const still = window.matchMedia('(prefers-reduced-motion: reduce)');
    let leg = 0, clock = 0, last = 0, arrived = false, version = 0, frame = 0, visible = true;

    const setOrbit = (deg, trailOpacity) => {
      ui.orbit.setAttribute('transform', `rotate(${deg.toFixed(2)} ${CX} ${CY})`);
      ui.trail.style.opacity = trailOpacity.toFixed(3);
    };
    const restart = (node, cls) => {
      node.classList.remove(cls);
      node.getBoundingClientRect();
      node.classList.add(cls);
    };
    const setVersion = (next, flash) => {
      version = next;
      ui.version.textContent = next === 1 ? '1 rule' : next + ' rules';
      if (flash) restart(ui.coreBox, flash);
    };
    const setGrowth = (id, state) => {
      const item = ui.growth[id];
      if (!item) return;
      item.dot.dataset.state = item.edge.dataset.state = state;
    };
    const pulse = (stationIndex, id, tone) => {
      const item = ui.growth[id];
      if (!item) return;
      const [x, y] = polar(stationAngle(stationIndex));
      const node = svgEl('line', {
        class: `lh-pulse lh-tone-${tone}`, pathLength: 1,
        x1: x, y1: y, x2: CX + item.node.x, y2: CY + item.node.y
      }, ui.pulses);
      node.addEventListener('animationend', () => node.remove(), { once: true });
    };
    const activate = (index, lap) => {
      ui.buttons.forEach((button, i) => button.classList.toggle('is-active', i === index));
      ui.stationDots.forEach((dot, i) => dot.classList.toggle('is-active', i === index));
      const button = ui.buttons[index];
      button.querySelector('.lh-note > span').textContent = NOTES[lap.kind][index];
      if (index === 0) {
        [...button.querySelectorAll('.lh-votes b')].forEach((dot, i) => { dot.dataset.vote = VOTES[lap.kind][i]; });
      }
      restart(ui.stationDots[index], 'is-ping');
    };
    const arrive = (index, lap) => {
      activate(index, lap);
      if (index === 2 && lap.node) { setGrowth(lap.node, 'candidate'); pulse(2, lap.node, 'mint'); }
      if (index === 3 && lap.kind === 'accept') { setGrowth(lap.node, 'solid'); pulse(3, lap.node, 'mint'); setVersion(version + 1, 'is-pass'); }
      if (index === 3 && lap.kind === 'skip') { setGrowth(lap.node, 'hidden'); restart(ui.coreBox, 'is-skip'); }
    };
    const resetGraph = () => {
      Object.keys(ui.growth).forEach(id => setGrowth(id, 'hidden'));
      ui.buttons.forEach(button => button.classList.remove('is-active'));
      ui.stationDots.forEach(dot => dot.classList.remove('is-active'));
      setVersion(0, 'is-reset');
    };

    function tick(now) {
      frame = 0;
      if (!visible || still.matches) return;
      clock += Math.min(now - (last || now), 64);
      last = now;
      const lap = LAPS[Math.floor(leg / 4) % LAPS.length];
      const start = stationAngle(leg % 4) - 90;
      if (clock < TRAVEL) {
        const p = clock / TRAVEL;
        setOrbit(start + 90 * ease(p), Math.min(1, easeSpeed(p) / 1.5));
        if (p > .86 && !arrived) { arrived = true; arrive(leg % 4, lap); }
      } else {
        setOrbit(start + 90, 0);
        if (!arrived) { arrived = true; arrive(leg % 4, lap); }
        if (clock >= TRAVEL + DWELL) {
          clock = 0; arrived = false; leg += 1;
          if (leg % (4 * LAPS.length) === 0) resetGraph();
        }
      }
      frame = requestAnimationFrame(tick);
    }
    const play = () => {
      if (frame || still.matches || !visible) return;
      last = 0;
      frame = requestAnimationFrame(tick);
    };
    const showStill = () => {
      setGrowth('g1', 'solid'); setGrowth('g3', 'solid'); setGrowth('g2', 'candidate');
      setVersion(2);
      setOrbit(stationAngle(2), 0);
      ui.buttons.forEach((button, i) => button.classList.toggle('is-active', i === 2));
      ui.stationDots.forEach((dot, i) => dot.classList.toggle('is-active', i === 2));
      host.classList.add('is-still');
    };

    ui.buttons.forEach((button, index) => button.addEventListener('click', () => {
      host.dispatchEvent(new CustomEvent('loopstation', { bubbles: true, detail: { index } }));
    }));
    // Narrow hosts crop the empty sides of the drawing and move the labels below it.
    const fit = () => {
      const compact = host.clientWidth < 470;
      host.classList.toggle('is-compact', compact);
      ui.svg.setAttribute('viewBox', compact ? '116 36 448 448' : '0 0 680 520');
    };
    if ('ResizeObserver' in window) new ResizeObserver(fit).observe(host);
    fit();
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(entries => {
        visible = entries[0].isIntersecting && !document.hidden;
        if (visible) play();
      }, { threshold: .05 }).observe(host);
    }
    document.addEventListener('visibilitychange', () => {
      visible = !document.hidden;
      if (visible) play();
    });
    const applyMotion = () => {
      if (still.matches) showStill();
      else { host.classList.remove('is-still'); play(); }
    };
    still.addEventListener?.('change', applyMotion);
    setOrbit(stationAngle(3), 0);
    applyMotion();
  }

  window.rushLoopHero = { mount };
  const auto = () => document.querySelectorAll('[data-loop-hero]').forEach(mount);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', auto);
  else auto();
})();
