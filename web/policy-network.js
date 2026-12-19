// The map shows relationships, never probabilities or decision precedence.
// Keep node positions stable while filtering and tracing. D3 owns pan, zoom,
// dragging and accessible SVG elements. No simulation is running in the background.
const RushPolicyNetwork = (() => {
  const W = 1080, H = 720;
  const glyphs = {
    root: 'M12 2 1 8l11 6 11-6ZM2 13l10 5 10-5M2 17l10 5 10-5',
    positive: 'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z',
    boundary: 'M12 2 2 12l10 10 10-10ZM12 8v5m0 3v.1',
    exception: 'm12 2 9 4v6c0 5-6 9-9 10-3-1-9-5-9-10V6ZM8 12h8',
    negative: 'M2 7h5l2-3h6l2 3h5v13H2ZM12 10a3.5 3.5 0 1 0 .01 7A3.5 3.5 0 0 0 12 10',
    provenance: 'M5 2h10l4 4v16H5ZM14 2v6h5m-11 6 3 3 5-6',
    other: 'M12 2 3 7v10l9 5 9-5V7Z'
  };
  const captions = {
    'GA.root':'GenAI policy', 'MD.root':'Digit policy',
    'GA.visual_artifacts':'Visual artifacts', 'GA.surface_texture':'Surface texture',
    'GA.visual_artifacts.anatomy.hands':'Anatomy & hands', 'GA.visual_artifacts.eyes':'Eyes & gaze',
    'GA.visual_artifacts.repeated_details':'Repeated details', 'GA.visual_artifacts.text_symbols':'Text & symbols',
    'GA.visual_artifacts.natural_scene_pseudo_detail':'Nature details', 'GA.visual_artifacts.nature_wildlife':'Wildlife',
    'GA.scene_geometry.inconsistent_perspective':'Perspective', 'GA.surface_texture.over_smoothed':'Smoothing',
    'GA.surface_texture.plastic_skin':'Plastic skin', 'GA.boundary.photo_editing':'Photo editing',
    'GA.boundary.low_quality_uncertain':'Low quality', 'GA.boundary.cgi_game_render':'CGI & games',
    'GA.exception.compression_artifacts':'Compression', 'GA.exception.medical_prosthetic':'Prosthetics',
    'GA.negative.authentic_photo':'Authentic photo', 'GA.provenance.synthetic_disclosure':'AI disclosure'
  };
  function category(node) {
    const { id, node_type: type, polarity } = node;
    if (type === 'root' || id.endsWith('.root')) return 'root';
    for (const kind of ['boundary','exception','provenance','negative']) {
      if (id.includes('.' + kind + '.') || type === kind) return kind;
    }
    if (polarity === 'negative') return 'negative';
    if (type === 'category' || type === 'digit_class' || polarity === 'positive') return 'positive';
    return 'other';
  }

  function positions(nodes, center) {
    const rest = nodes.filter(n => n !== center);
    // Put highly connected clauses near the root. Preserve the digit order
    // when the graph is a single ring. Distance has no semantic meaning.
    const inner = rest.length > 12 ? Math.round(rest.length * .35) : 0;
    if (inner) rest.sort((a, b) => b.degree - a.degree);
    const point = (node, x, y, r) => Object.assign(node, { x, y, r });
    if (center) point(center, W / 2, H / 2 - 12, 37);
    for (const [ring, rx, ry] of [
      [rest.slice(0, inner), 229, 146],
      [rest.slice(inner), 423, 288]
    ]) {
      ring.forEach((node, i) => {
        const theta = i * 2 * Math.PI / ring.length;
        point(node, W / 2 + rx * Math.sin(theta), H / 2 - 12 - ry * Math.cos(theta), 23);
      });
    }
  }

  function mount({ wrap, nodes, edges, root, version, esc, index, inspect, onFocus, pulse }) {
    const byId = new Map(nodes.map((node, i) => [node.id, {
      ...node, kind: category(node), key: node.id === root ? 'R' : node.id.match(/^MD\.digit\.(\d)$/)?.[1] ?? String(i),
      caption: captions[node.id] || node.title || node.id,
      degree: edges.filter(e => e.sourceId === node.id || e.targetId === node.id).length
    }]));
    const all = Array.from(byId.values());
    const options = all.map(n => `<option value="${esc(n.id)}">${esc(n.key)} · ${esc(n.title || n.id)}</option>`).join('');
    const kinds = [...new Set(all.map(n => n.kind))];
    const types = [...new Set(edges.map(e => e.kind))].sort();
    const icon = d => `<svg aria-hidden="true" class="glyph" viewBox="0 0 24 24"><path d="${d}"/></svg>`;
    wrap.innerHTML = `
      <div class="net-tools">
        <label class="net-search">${icon('M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z')}
          <input id="netSearch" type="search" placeholder="Search guidelines or IDs" aria-label="Search guidelines or IDs" autocomplete="off"></label>
        <select id="netType" aria-label="Filter by relationship">
          <option value="">All relationships</option>
          ${types.map(t => `<option value="${esc(t)}">${esc(t.replaceAll('_', ' '))}</option>`).join('')}
        </select>
        <button id="netTrace" type="button" aria-pressed="false">${icon('M6 6h11a4 4 0 0 1 0 8H8a3 3 0 1 0 0 6h10M6 3a3 3 0 1 0 0 6 3 3 0 0 0 0-6Zm12 14 3 3-3 3')}Trace path</button>
        <button type="button" id="netExpand" aria-label="Expand graph" title="Expand graph">${icon('M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6')}</button>
      </div>
      <div id="netRoute" hidden>
        <label>From<select id="policyNodePicker"><option value="">Choose a guideline</option>${options}</select></label>
        <label>To<select id="netEnd"><option value="">Choose a guideline</option>${options}</select></label>
        <button type="button" id="netClose">Done</button>
      </div>
      <div class="net-body">
        <div class="net-space">
          <div class="net-canvas">
            <svg id="policyGraphSvg" viewBox="0 0 ${W} ${H}" role="group" aria-label="Policy graph ${esc(version)}"></svg>
            <div class="net-zoom">
              <button type="button" data-scale="1.3" aria-label="Zoom in">+</button>
              <button type="button" data-scale="0.77" aria-label="Zoom out">−</button>
              <button type="button" data-scale="reset" aria-label="Reset graph zoom and position" title="Reset graph zoom and position">${icon('M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M9 12h6m-3-3v6')}</button>
            </div>
            <div id="netTip" role="tooltip" hidden></div>
          </div>
          <div class="net-legend" role="group" aria-label="Highlight a category">${kinds.map(kind =>
            `<button type="button" data-kind="${kind}" aria-pressed="false"><i></i>${kind === 'positive' && root === 'MD.root' ? 'digit' : kind}</button>`).join('')}
          </div>
        </div>
        <aside id="policyGraphPanel" tabindex="-1" aria-label="Guideline inspector" aria-live="polite"></aside>
      </div>`;

    const get = selector => wrap.querySelector(selector);
    const panel = get('#policyGraphPanel');
    const search = get('#netSearch');
    const type = get('#netType');
    const start = get('#policyNodePicker');
    const end = get('#netEnd');
    const route = get('#netRoute');
    const tip = get('#netTip');
    let focus = '', kind = '', trail = [];
    let shown = all;
    let showingEdges = edges;
    let path = null;
    let matches = null;
    const svg = d3.select(get('#policyGraphSvg'));
    const viewport = svg.append('g');
    const zoom = d3.zoom().scaleExtent([.55, 4.5]).on('zoom', e => {
      viewport.attr('transform', e.transform);
      svg.classed('net-zoomed', e.transform.k >= 1.55);
      tip.hidden = true;
    });
    svg.call(zoom);
    const layer = viewport.append('g').attr('class', 'net-wires');
    const groups = viewport.append('g').selectAll('g').data(all).join('g')
      .attr('class','net-node').attr('data-kind', n => n.kind).attr('data-id',n => n.id)
      .attr('role','button').attr('tabindex',0).attr('aria-controls','policyGraphPanel')
      .attr('aria-label', n => `${n.title || n.id} · ${n.degree} links`);
    for (const cls of ['net-halo','net-ring','net-core']) groups.append('circle').attr('class',cls);
    groups.append('path').attr('class','net-symbol').attr('d',n => glyphs[n.kind]);
    groups.append('text').attr('class','net-key').attr('dy','.35em').text(n => n.key);
    groups.append('text').attr('class','net-caption').text(n => n.caption.length > 20 ? n.caption.slice(0,19) + '…' : n.caption);
    groups.filter(n => pulse.has(n.id)).classed('net-new',true).each(n => pulse.delete(n.id));

    let links;
    function draw() {
      groups.attr('transform', n => `translate(${n.x},${n.y})`);
      links.attr('d', e => {
        const a = byId.get(e.sourceId), b = byId.get(e.targetId);
        const bend = e.kind.startsWith('subtype') ? .045 : .14;
        const x = (a.x + b.x) / 2 + (a.y - b.y) * bend;
        const y = (a.y + b.y) / 2 + (b.x - a.x) * bend;
        return `M${a.x},${a.y} Q${x},${y} ${b.x},${b.y}`;
      });
    }
    function layout() {
      positions(all, byId.get(root));
      const selected = new Set(shown.map(n => n.id));
      const center = byId.get(focus);
      if (center && route.hidden) positions(shown, center);
      groups.classed('net-off', n => !selected.has(n.id))
        .attr('tabindex', n => selected.has(n.id) ? 0 : -1)
        .attr('aria-pressed', n => n.id === focus)
        .classed('net-picked', n => n.id === focus || (!route.hidden && n.id === end.value))
        .classed('net-root', n => n.id === root);
      groups.select('.net-core').attr('r', n => n.r);
      groups.select('.net-ring').attr('r', n => n.r + 5);
      groups.select('.net-halo').attr('r', n => n.r + 15);
      groups.select('.net-symbol').attr('transform', n => `scale(${n.r/22}) translate(-12,-12)`);
      groups.select('.net-caption').attr('y', n => n.r + 26);
      links = layer.selectAll('path').data(showingEdges).join('path')
        .attr('data-rel',e => e.kind).classed('net-inferred',e => !!e.synthetic)
        .classed('net-path', e => !!path?.includes(e))
        .classed('net-faded',e => !!path?.length && !path.includes(e))
        .on('pointerenter', (event, e) => {
          if (event.pointerType === 'touch') return;
          const from = byId.get(e.sourceId), to = byId.get(e.targetId);
          const bounds = svg.node().getBoundingClientRect();
          tip.innerHTML = `<small>${esc(e.kind.replaceAll('_',' '))}</small>
            <b>${esc(from.caption)} → ${esc(to.caption)}</b>
            <span>${esc(e.synthetic ? 'Inferred' : e.provenance || 'Policy graph')} · ${esc(e.version || version)}</span>`;
          positionTip((event.clientX-bounds.x)/bounds.width, (event.clientY-bounds.y)/bounds.height);
        })
        .on('pointerleave', clearTip);
      groups.classed('net-faded', n => (matches && !matches.includes(n)) ||
        (!!path?.length && !path.some(e => e.sourceId === n.id || e.targetId === n.id)));
      draw();
      svg.call(zoom.transform, d3.zoomIdentity);
    }

    function displayTip(n) {
      const { x, y, k } = d3.zoomTransform(svg.node());
      tip.innerHTML = `<b>${esc(n.title || n.id)}</b><small>${esc(n.id)}</small>
        <span>${esc(n.status || 'unknown')} · ${esc(n.polarity || 'mixed')} · ${n.degree} links</span>`;
      positionTip((n.x*k+x)/W, (n.y*k+y)/H);
      links.classed('net-hover',e => e.sourceId === n.id || e.targetId === n.id);
    }

    function positionTip(px, py) {
      tip.hidden = false;
      tip.style.left = `clamp(8px, calc(${px*100}% - 118px), 100% - ${tip.offsetWidth+8}px)`;
      tip.style.top = py > .48 ? `calc(${py*100}% - ${tip.offsetHeight+32}px)` : `calc(${py*100}% + 35px)`;
    }

    function clearTip() {
      tip.hidden = true;
      links?.classed('net-hover', false);
    }
    groups.call(d3.drag().on('start',clearTip).on('drag',(e,n) => {
      n.x = Math.max(44, Math.min(W-44, e.x));
      n.y = Math.max(44, Math.min(H-70, e.y));
      draw();
    })).on('pointerenter',(e,n) => { if (e.pointerType !== 'touch') displayTip(n); })
      .on('pointerleave blur', clearTip).on('focus',(e,n) => displayTip(n))
      .on('click',(e,n) => { e.stopPropagation(); pick(n.id); })
      .on('keydown',(e,n) => {
        if (['Enter',' '].includes(e.key)) { e.preventDefault(); pick(n.id); }
      });

    function renderPath() {
      const from = start.value, to = end.value;
      path = from && to ? RushGraphPath.shortest(showingEdges, from, to) : null;
      let id = from;
      const step = node => `<button type="button" data-node-id="${esc(node.id)}">${esc(node.title || node.id)}</button>`;
      let html = `<h3>Connection trace · ${esc(version)}</h3><p>Pick two guidelines on the map or from the lists. The search follows links in either direction. Arrows show their recorded direction.</p>`;
      if (from) html += step(byId.get(from));
      if (from && to) {
        if (!path) html += '<p>No connection with the current relationship filter.</p>';
        else if (!path.length) html += '<p>Choose two different guidelines.</p>';
        else {
          for (const e of path) {
            const forward = e.sourceId === id;
            id = forward ? e.targetId : e.sourceId;
            html += `<div class="net-step">${forward ? '↓' : '↑'} ${esc(e.kind.replaceAll('_',' '))}
              <small>${esc(e.synthetic ? 'Inferred' : e.provenance || 'Policy graph')} ${esc(e.version || '')}</small></div>
              ${step(byId.get(id))}`;
          }
          html += `<p>Shortest path · ${path.length} link${path.length === 1 ? '' : 's'} · ${esc(version)}</p>`;
        }
      }
      panel.innerHTML = `<div class="net-trace">${html}</div>`;
    }

    function update() {
      clearTip();
      const query = search.value.toLowerCase().trim();
      const filtered = edges.filter(e => !type.value || e.kind === type.value);
      path = null;
      matches = null;
      if (!route.hidden) {
        shown = all;
        showingEdges = filtered;
        renderPath();
      } else if (focus) {
        showingEdges = filtered.filter(e => e.sourceId === focus || e.targetId === focus);
        const ids = new Set(showingEdges.flatMap(e => [e.sourceId, e.targetId]));
        shown = all.filter(n => ids.has(n.id) || n.id === focus);
        inspect(nodes.find(n => n.id === focus), showingEdges, trail.length > 0);
      } else {
        matches = all.filter(n => (!kind || n.kind === kind) &&
          (!query || [n.id, n.title, n.status, n.polarity, n.node_type].join(' ').toLowerCase().includes(query)));
        const ids = new Set(matches.map(n => n.id));
        showingEdges = filtered.filter(e => ids.has(e.sourceId) || ids.has(e.targetId));
        const connected = new Set(showingEdges.flatMap(e => [e.sourceId, e.targetId]));
        shown = matches.filter(n => !type.value || connected.has(n.id));
        panel.innerHTML = index(shown);
        // Keep both endpoints of every displayed edge. The list stays
        // restricted to matches even when neighbors are drawn for context.
        for (const node of all) if (!ids.has(node.id) && connected.has(node.id)) shown.push(node);
      }
      panel.scrollTop = 0;
      get('#netTrace').setAttribute('aria-pressed', String(!route.hidden));
      search.disabled = !route.hidden;
      wrap.querySelectorAll('.net-legend button').forEach(btn => {
        btn.disabled = !route.hidden;
        btn.setAttribute('aria-pressed', String(btn.dataset.kind === kind));
      });
      layout();
    }

    function choose(id, remember = true) {
      if (id && !byId.has(id)) return;
      if (remember && id && focus && focus !== id) trail.push(focus);
      if (!id) trail = [];
      focus = id || '';
      onFocus(focus);
      start.value = focus;
      end.value = '';
      route.hidden = true;
      kind = search.value = '';
      update();
    }
    function pick(id) {
      if (route.hidden) {
        choose(id);
        if (window.matchMedia('(max-width: 1000px)').matches) panel.scrollIntoView({block:'nearest'});
      }
      else {
        if (!start.value || end.value) { start.value = id; end.value = ''; }
        else end.value = id;
        focus = start.value;
        update();
      }
    }
    function toggleTrace() {
      if (!route.hidden) return choose(start.value, false);
      kind = search.value = '';
      trail = [];
      route.hidden = false;
      update();
    }

    start.onchange = () => { focus = start.value; trail = []; update(); };
    end.onchange = update;
    type.onchange = update;
    search.oninput = () => {
      focus = start.value = '';
      trail = [];
      onFocus(null);
      update();
    };
    search.onkeydown = event => {
      if (event.key === 'Enter' && shown.length && matches?.includes(shown[0])) choose(shown[0].id);
    };
    get('#netTrace').onclick = toggleTrace;
    get('#netClose').onclick = toggleTrace;
    const setFullLabel = () => {
      const enlarged = !!document.fullscreenElement || wrap.classList.contains('net-large');
      const label = enlarged ? 'Exit expanded graph' : 'Expand graph';
      get('#netExpand').setAttribute('aria-label', label);
      get('#netExpand').title = label;
    };
    wrap.onfullscreenchange = setFullLabel;
    get('#netExpand').onclick = async () => {
      if (wrap.classList.contains('net-large')) wrap.classList.remove('net-large');
      else if (document.fullscreenElement === wrap) await document.exitFullscreen();
      else {
        try { await wrap.requestFullscreen(); }
        catch { wrap.classList.toggle('net-large'); }
      }
      setFullLabel();
    };
    wrap.onkeydown = event => {
      if (event.key !== 'Escape') return;
      if (wrap.classList.contains('net-large')) { wrap.classList.remove('net-large'); setFullLabel(); }
      else if (!route.hidden) toggleTrace();
      else if (focus) choose(null);
    };
    wrap.querySelectorAll('.net-legend button').forEach(btn => {
      btn.onclick = () => {
        kind = kind === btn.dataset.kind ? '' : btn.dataset.kind;
        focus = start.value = '';
        trail = [];
        onFocus(null);
        update();
      };
    });
    wrap.querySelectorAll('[data-scale]').forEach(btn => {
      btn.onclick = () => {
        const scale = btn.dataset.scale;
        if (scale === 'reset') layout();
        else svg.call(zoom.scaleBy, Number(scale));
      };
    });
    panel.onclick = event => {
      const btn = event.target.closest('button');
      if (!btn) return;
      if (btn.id === 'netBack') choose(trail.pop(), false);
      else if (btn.id === 'policyGraphClear') { type.value = ''; choose(null); }
      else if (btn.dataset.nodeId) choose(btn.dataset.nodeId);
      else return;
      panel.focus({ preventScroll: true });
    };
    update();
    return id => { type.value = ''; choose(id); };
  }
  return { mount, category };
})();
