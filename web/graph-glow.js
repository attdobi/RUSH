// Light on the two drawings of Prompt lab. On the policy graph, lights travel along the links and what
// a run learned glows. In the decision tree, each light takes one branch after another down to an answer.
// policy-graph.js and tree-view.js draw, and call this after each draw. Without this file, or for someone
// who asks their device for less motion, the drawings are the same pictures standing still.
(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  // Each kind of node as a lit ball: its highlight, its colour and its shade.
  const BALLS = {
    root: ['#d9d5ff', '#7f70ff', '#4636d8'], positive: ['#b4ffe9', '#22cba0', '#0b8063'], boundary: ['#ffe5bb', '#ffa345', '#bd6212'],
    exception: ['#efd9ff', '#ac6df7', '#6d2dbd'], negative: ['#ffcdd9', '#f55d85', '#aa2049'], provenance: ['#d0f0ff', '#38afee', '#10659f'],
    other: ['#eceaf6', '#a29fbd', '#64617f']
  };
  // The light on a link has the colour of the link.
  const LIGHTS = { 'root-link': '164,150,255', 'same-family': '60,232,188', 'cross-family': '255,186,105', 'confused-with': '255,132,150', misread: '255,132,150' };
  const STEPS = 40, TAIL = 12;
  const quiet = window.matchMedia('(prefers-reduced-motion: reduce)');
  const small = window.matchMedia('(max-width: 600px)');

  // One canvas behind a drawing. It paints only while someone can see it.
  function stage(host, busy, paint) {
    const canvas = document.createElement('canvas'), pen = canvas.getContext('2d');
    let seen = false, frame = 0, last = 0;
    canvas.className = 'graph-glow';
    canvas.setAttribute('aria-hidden', 'true');
    host.prepend(canvas);
    const on = () => seen && !document.hidden && !quiet.matches && canvas.isConnected && busy();
    const clear = () => { pen.setTransform(1, 0, 0, 1, 0, 0); pen.clearRect(0, 0, canvas.width, canvas.height); };
    function tick(now) {
      frame = 0;
      if (!on()) { clear(); return; }
      // Thirty pictures a second are enough, and spare a phone's battery.
      if (now - last >= (small.matches ? 32 : 15)) {
        last = now;
        clear();
        pen.globalCompositeOperation = 'lighter';
        paint(pen, now);
      }
      frame = window.requestAnimationFrame(tick);
    }
    const wake = () => { if (!frame && on()) frame = window.requestAnimationFrame(tick); };
    new IntersectionObserver((entries) => { seen = entries.at(-1).isIntersecting; wake(); }).observe(host);
    document.addEventListener('visibilitychange', wake);
    quiet.addEventListener?.('change', wake);
    const size = (w, h) => {
      const k = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(w * k);
      canvas.height = Math.round(h * k);
      return k;
    };
    return { canvas, wake, size, get running() { return Boolean(frame); } };
  }

  // A path as points, so that a light can follow it without asking the picture again.
  function pointsOf(path) {
    const length = path.getTotalLength();
    return length ? Array.from({ length: STEPS + 1 }, (_, j) => { const p = path.getPointAtLength(length * j / STEPS); return [p.x, p.y]; }) : null;
  }
  function at(points, u) {
    const f = Math.max(0, Math.min(1, u)) * STEPS, i = Math.min(STEPS - 1, Math.floor(f)), r = f - i, [a, b] = [points[i], points[i + 1]];
    return [a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r];
  }
  function spot(pen, [x, y], r, rgb, bright) {
    const glow = pen.createRadialGradient(x, y, 0, x, y, r);
    glow.addColorStop(0, `rgba(${rgb},${bright.toFixed(3)})`);
    glow.addColorStop(1, `rgba(${rgb},0)`);
    pen.fillStyle = glow;
    pen.fillRect(x - r, y - r, r * 2, r * 2);
  }
  // A light at u on its way, with a tail behind it.
  function light(pen, points, u, tail, r, rgb, bright) {
    for (let s = TAIL - 1; s >= 0; s -= 1) {
      const v = u - tail * s / TAIL;
      if (v < 0) continue;
      const [x, y] = at(points, v), f = 1 - s / TAIL;
      pen.beginPath();
      pen.arc(x, y, r * f + 0.3, 0, 7);
      pen.fillStyle = `rgba(${rgb},${(bright * f * f).toFixed(3)})`;
      pen.fill();
    }
    spot(pen, at(points, u), 10, rgb, bright * 0.45);
  }

  // ---- the policy graph -------------------------------------------------------

  let view = null, graph = null, links = [], rings = [], box = { sx: 1, sy: 1 }, later = 0;

  function paints(svg) {
    if (svg.querySelector('#glowPaints')) return;
    const defs = document.createElementNS(NS, 'defs');
    defs.id = 'glowPaints';
    defs.innerHTML = Object.entries(BALLS).map(([kind, [high, mid, shade]]) => `<radialGradient id="glow-${kind}" cx=".34" cy=".27" r=".86"><stop offset="0" stop-color="${high}"/><stop offset=".5" stop-color="${mid}"/><stop offset="1" stop-color="${shade}"/></radialGradient>
      <radialGradient id="glow-${kind}-halo"><stop offset=".3" stop-color="${mid}" stop-opacity=".5"/><stop offset=".62" stop-color="${mid}" stop-opacity=".16"/><stop offset="1" stop-color="${mid}" stop-opacity="0"/></radialGradient>`).join('')
      + '<radialGradient id="glow-learned-halo"><stop offset=".3" stop-color="#b9a8ff" stop-opacity=".95"/><stop offset=".6" stop-color="#8f74ff" stop-opacity=".38"/><stop offset="1" stop-color="#8f74ff" stop-opacity="0"/></radialGradient>';
    svg.prepend(defs);
  }

  function paintGraph(pen, now) {
    const t = window.d3.zoomTransform(view.svgNode);
    pen.setTransform(t.k * box.sx, 0, 0, t.k * box.sy, t.x * box.sx, t.y * box.sy);
    for (const link of links) {
      // A link that a selection, a search or the legend dims carries no light.
      if (link.path.matches('.dimmed,.hover-dim,.is-faded,.off-path')) continue;
      const lit = link.path.matches('.trace,.hover-trace,.on-path'), strong = link.strong || lit;
      const u = (now / (strong ? 3800 : 7200) + link.off) % 1;
      light(pen, link.points, u, strong ? 0.22 : 0.13, strong ? 2.4 : 1.6, link.rgb, (lit ? 1 : link.strong ? 0.85 : 0.5) * Math.sin(Math.PI * u));
    }
    // A rule that has just joined sends out one ring.
    rings = rings.filter((ring) => now - ring.at < 1300);
    for (const ring of rings) {
      const f = (now - ring.at) / 1300;
      if (f < 0) continue;
      pen.beginPath();
      pen.arc(ring.x, ring.y, ring.r + 6 + 46 * (1 - (1 - f) ** 3), 0, 7);
      pen.lineWidth = 2.5 * (1 - f) + 0.2;
      pen.strokeStyle = `rgba(185,168,255,${(0.9 * (1 - f)).toFixed(3)})`;
      pen.stroke();
    }
  }

  function fit() {
    const { width, height } = view.canvas.getBoundingClientRect(), k = graph.size(width, height);
    box = { sx: width / view.width * k, sy: height / view.height * k };
  }

  function drawn(v, { moving = false } = {}) {
    if (view !== v) {
      view = v;
      graph = stage(v.canvas, () => view === v && Boolean(links.length || rings.length), paintGraph);
      paints(v.svgNode);
      new ResizeObserver((_, self) => { if (view === v) fit(); else self.disconnect(); }).observe(v.canvas);
    }
    // Written on the shape itself: a paint named in a style sheet is not found by every browser.
    v.nodes.selectAll('g.policy-node').each(function each(d) {
      // The steps, digits, pairs and lines of a digit graph (digit-web.js, pair-web.js) have paints of their own.
      if (['labeled', 'change', 'pair', 'line'].includes(d.kind)) { this.querySelector('.policy-node-shape').style.fill = ''; return; }
      const kind = d.kind === 'answer' ? 'positive' : BALLS[d.kind] ? d.kind : 'other';
      this.querySelector('.policy-node-shape').style.fill = `url(#glow-${kind})`;
      this.querySelector('.policy-node-glow').style.fill = `url(#glow-${d.learned === 'added' ? 'learned' : kind}-halo)`;
    });
    // While the links are on their way the lights rest.
    window.clearTimeout(later);
    if (moving) {
      const now = performance.now();
      links = [];
      rings.push(...v.model.nodes.filter((d) => d.isNew && d.kind !== 'root').slice(0, 6).map((d, i) => ({ x: d.x, y: d.y, r: d.r, at: now + 380 + i * 90 })));
      graph.wake();
    }
    later = window.setTimeout(moved, moving ? 640 : 0);
  }

  function moved() {
    if (!view?.model) return;
    fit();
    links = [...view.svgNode.querySelectorAll('path.policy-link:not(.is-filtered,.is-bare)')].map((path, i) => {
      const points = pointsOf(path), d = window.d3.select(path).datum(), kind = Object.keys(LIGHTS).find((k) => path.classList.contains(k));
      if (!points || !d || !kind) return null;
      // From the main question outward.
      if (d.targetId === view.layout.rootId) points.reverse();
      return { path, points, rgb: LIGHTS[kind], strong: kind === 'root-link' || kind === 'same-family', off: (i * 0.37) % 1 };
    }).filter(Boolean);
    graph.wake();
  }

  // ---- the decision tree ------------------------------------------------------

  const HOP = 780, REST = 170, GLOW = 900, WAY = '196,186,255', ANSWER = '70,238,190';
  let tree = null;

  // A way from the first question to an answer. Where the run counted its training answers, a branch
  // gets as many lights as its share of them.
  function route() {
    const marked = tree.svg.classList.contains('has-path'), way = [];
    let id = 'r';
    for (;;) {
      const next = (tree.from.get(id) || []).filter((link) => !marked || link.group.classList.contains('is-path'));
      if (!next.length) break;
      const sum = next.reduce((all, link) => all + link.weight, 0);
      let pick = Math.random() * sum;
      const link = next.find((one) => (pick -= one.weight) <= 0) || next.at(-1);
      way.push(link);
      id = link.to;
    }
    return { marked, way };
  }

  function paintTree(pen, now) {
    const marked = tree.svg.classList.contains('has-path');
    pen.setTransform(tree.k, 0, 0, tree.k, 0, 0);
    for (const one of tree.lights) {
      // A chosen way gets three lights, one after the other.
      if (one.way && one.marked !== marked) { one.way = null; one.first = one.i * 900; }
      if (marked && one.i > 2) continue;
      if (!one.way) Object.assign(one, route(), { at: now + (one.first ?? (marked ? 0 : Math.random() * 500)) });
      delete one.first;
      const t = now - one.at, hop = Math.floor(t / (HOP + REST)), link = one.way[hop];
      if (t < 0) continue;
      if (!link) {
        // It has arrived: its answer lights up for a moment.
        const end = one.way.at(-1), f = (t - one.way.length * (HOP + REST)) / GLOW;
        if (!end || f >= 1) { one.way = null; continue; }
        if (!end.last) continue;
        pen.beginPath();
        pen.ellipse(end.x, end.y, end.w / 2 + 2 + 15 * f, end.h / 2 + 2 + 15 * f, 0, 0, 7);
        pen.lineWidth = 3 * (1 - f) + 0.2;
        pen.strokeStyle = `rgba(${ANSWER},${(0.9 * (1 - f)).toFixed(3)})`;
        pen.stroke();
        continue;
      }
      const u = Math.min(1, (t - hop * (HOP + REST)) / HOP), eased = u * u * (3 - 2 * u);
      if (u < 1) light(pen, link.points, eased, 0.34, 3, link.last ? ANSWER : WAY, 0.95);
    }
  }

  function grown(host, svg, geometry, { moving = false, zoom = 1 } = {}) {
    if (!tree) tree = { svg, from: new Map(), lights: [], later: 0, stage: stage(host, () => tree.from.size > 0, paintTree) };
    window.clearTimeout(tree.later);
    tree.from = new Map();
    // While the tree moves, the lights rest and take no room, so that nothing but the tree sets its place.
    if (moving) Object.assign(tree.stage.canvas.style, { width: '0', height: '0' });
    tree.later = window.setTimeout(() => {
      const { width, height } = geometry, items = new Map(geometry.links.map((link) => [link.id, link])), from = new Map();
      tree.k = tree.stage.size(width, height);
      Object.assign(tree.stage.canvas.style, { width: `${width * zoom}px`, height: `${height * zoom}px` });
      window.d3.select(svg).selectAll('g.tv-link').each(function each(d) {
        const link = items.get(d.id), points = pointsOf(this.querySelector('path'));
        if (!link || !points) return;
        const { x, y, w, h, node } = link.to;
        const one = { group: this, points, to: link.id, x, y, w, h, last: node.kind === 'leaf', weight: link.share == null ? 1 : Math.max(0.02, link.share) };
        from.set(link.from.id, [...(from.get(link.from.id) || []), one]);
      });
      tree.from = from;
      const many = Math.min(9, 3 + Math.round(geometry.links.length / 3));
      tree.lights = Array.from({ length: many }, (_, i) => ({ i, first: i * 620 }));
      tree.stage.wake();
    }, moving ? 640 : 0);
  }

  window.rushGraphGlow = {
    drawn, moved, grown,
    get lights() { return { links: links.length, graph: Boolean(graph?.running), branches: tree ? [...tree.from.values()].flat().length : 0, tree: Boolean(tree?.stage.running) }; }
  };
})();
