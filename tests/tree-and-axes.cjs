// Read-only browser regressions with both demos and their recorded runs available.
// Install Playwright, then run with RUSH_BASE_URL pointing at a local preview.
// Optional RUSH_BROWSER=webkit exercises touch events with the Safari engine.
'use strict';
const assert = require('node:assert/strict');
const playwright = require('playwright');
const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);
const readApi = /^\/api\/(?:health|build-id|studies|area-stats|jobs|thumbnail|adjudication|runs(?:\/[^/]+\/status)?|experiments(?:\/exp-[^/]+(?:\/images)?)?|tree-experiments(?:\/texp-[^/]+(?:\/images(?:\/[tk]\d+)?)?)?|tree-forests(?:\/fexp-[^/]+)?|policy\/(?:versions|graph|images|render|proposals(?:\/[^/]+)?))$/;

async function preview(browser, width, check) {
  const mobile = width < 600;
  const ctx = await browser.newContext({
    viewport: { width, height: width === 430 ? 932 : mobile ? 844 : 940 }, isMobile: mobile,
    hasTouch: mobile, serviceWorkers: 'block'
  });
  const failures = [];
  const report = message => { failures.push(message); console.error(message); };
  try {
    await ctx.route('**/*', route => {
      const req = route.request(), url = new URL(req.url());
      const read = ['GET', 'HEAD'].includes(req.method());
      if (!read || url.origin !== origin ||
          (url.pathname.startsWith('/api/') && !readApi.test(url.pathname))) {
        report('Blocked ' + req.method() + ' ' + url.pathname);
        return route.abort();
      }
      return route.continue();
    });
    const page = await ctx.newPage();
    page.on('pageerror', err => report(err.message));
    page.setDefaultTimeout(15000);
    await check(page);
    assert.deepEqual(failures, []);
  } finally { await ctx.close(); }
}

async function selectNodes(page, dataset, width) {
  const mobile = width < 600;
  await page.goto(origin + '/web/?archive=1&demo=' + dataset + '#policy-tree', { waitUntil:'load' });
  await page.locator('#policy-tree #tvSvg g.tv-node.kind-leaf').first().waitFor();
  await page.evaluate(async mobile => {
    await document.fonts.ready;
    const tree = document.querySelector('#tvCanvas');
    // On a phone the details cover the foot of the screen, so the tree goes under the menu.
    tree.scrollIntoView({ block: mobile ? 'start' : 'center', behavior: 'instant' });
    if (mobile) scrollBy({ top: -130, behavior: 'instant' });
    tree.scrollLeft = tree.scrollWidth - tree.clientWidth;
  }, mobile);
  await page.waitForTimeout(700);
  const readPosition = () => {
    const tree = document.querySelector('#tvCanvas');
    const box = tree.getBoundingClientRect();
    return { x: scrollX, y: scrollY, left: tree.scrollLeft, top: tree.scrollTop,
      treeX: Math.round(box.x), treeY: Math.round(box.y) };
  };
  const before = await page.evaluate(readPosition);
  if (width === 390 && dataset === 'mnist') assert.equal(before.left, 0, 'The initial digit tree fits on a phone');
  for (const kind of ['leaf', 'question', 'leaf', 'question']) {
    const point = await page.evaluate(kind => {
      const visible = [...document.querySelectorAll('#policy-tree #tvSvg g.tv-node.kind-' + kind)]
        .map(node => {
          const rect = node.querySelector('.tv-node-shape').getBoundingClientRect();
          return { node, x: Math.round(rect.left + rect.width / 2), y: Math.round(rect.top + rect.height / 2) };
        })
        .filter(({node, x, y}) => document.elementFromPoint(x,y)?.closest('g.tv-node') === node);
      const hit = visible.find(p => p.node !== window.lastTreeNode?.[kind]) || visible[0];
      if (!hit) throw Error('No visible ' + kind + ' in tree');
      (window.lastTreeNode ||= {})[kind] = hit.node;
      return { x: hit.x, y: hit.y, label: hit.node.getAttribute('aria-label') };
    }, kind);
    if (mobile) await page.touchscreen.tap(point.x,point.y);
    else await page.mouse.click(point.x,point.y);
    await page.waitForTimeout(650); // Include any smooth scrolling and changed panel height.
    const selected = page.locator('#tvSvg g.tv-node[aria-pressed=true]');
    assert.equal(await selected.getAttribute('aria-label'), point.label);
    const details = page.locator('#tvPanel');
    const expected = point.label.replace(/^(Question \d+: |Leaf, decides )/, '');
    assert.equal(await details.locator('h4').innerText(), expected);
    assert.deepEqual(await page.evaluate(readPosition), before, dataset + ' ' + width + ' ' + kind + ': tree moved');
    const graph = await page.locator('#tvCanvas').boundingBox(), panel = await details.boundingBox();
    if (mobile) {
      // On a phone the details slide up over the foot of the page, and the tap can be undone.
      const foot = await page.evaluate(() => innerHeight);
      assert.ok(panel.y >= graph.y + 40 && panel.y + panel.height <= foot + 1, 'Details stay on screen and leave part of the tree free');
    }
    else assert.ok(panel.x >= graph.x + graph.width, 'Details belong beside the diagram on desktop');
  }
  console.log(dataset, width, 'position preserved, pan', before.left);
}

async function adjustAxes(page, width, demo, view, scope) {
  const checkWidth = async target => {
    await target.evaluate(el => window.scrollBy(0, el.getBoundingClientRect().top - 82));
    await page.waitForTimeout(250);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  };
  const run = demo === 'genai' ? '&run=exp-20261220T203715-1b5796' : '';
  await page.goto(origin + '/web/?archive=1&demo=' + demo + run + '#' + view, {waitUntil:'load'});
  const root = page.locator(scope);
  const at = q => root.locator(q).first();
  if (view==='lab-history' && !await page.locator('#runTimeline').evaluate(el=>el.open)) await page.locator('#runTimeline > summary').click();
  const panel = at('.audit-scale');
  await at('.audit-hit').waitFor();
  if (demo === 'genai') assert.equal(await page.locator('.digit-matrix').count(), 0);
  const ticks = () => root.locator('.audit-tt').allTextContents();
  const limits = await ticks();
  const hits = () => root.locator('.audit-hit').count();
  const n = await hits();
  const fill = async (axis,lo,hi) => {
    for (const [side,value] of [['min',lo],['max',hi]]) {
      await at('[data-limit="'+axis+'-'+side+'"]').fill(value);
    }
    await at('[data-scale-apply]').click();
  };
  console.log(width,demo,'automatic ticks',limits.join(' '),'points',n);
  assert.equal(await at('[data-scale-mode]').innerText(),'Auto');
  if (demo === 'genai' && await page.evaluate(() => window.rushRunAudit.run().experiment_id.endsWith('1b5796'))) {
    const x = await root.locator('.audit-hit').evaluateAll(els=>els.map(e=>e.getAttribute('cx')));
    assert.equal(new Set(x).size,1,'Every panel FPR was zero');
    assert.ok(limits.every(l=>parseFloat(l)<2 || (parseFloat(l)>=50 && parseFloat(l)<=70)));
    assert.match(await at('[data-scale-note]').textContent(),/FPR stayed at 0%/);
  }
  await checkWidth(panel);
  await at('.audit-ranges summary').click();
  await fill('x','0','0.005');
  await checkWidth(panel);
  assert.ok((await ticks()).some(t=>parseFloat(t)===0.005));
  assert.equal(await at('[data-scale-mode]').innerText(),'Manual FPR');
  assert.ok(await at('[data-limit=x-max]').evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  const edited = await ticks();
  await fill('y','80','60');
  assert.ok(await at('[data-scale-error]').isVisible());
  assert.deepEqual(await ticks(), edited);
  await fill('y','58','64');
  assert.ok((await ticks()).includes('58%'));
  assert.ok((await ticks()).some(t=>parseFloat(t)===0.005));
  assert.equal(await at('[data-scale-mode]').innerText(),'Manual');
  if (demo === 'genai' && await hits()) {
    const both = await ticks();
    await at('.audit-hit').click();
    await page.waitForTimeout(300);
    assert.deepEqual(await ticks(),both);
  }
  if (!(await at('[data-axis-auto=x]').isVisible())) await at('.audit-ranges summary').click();
  await at('[data-axis-auto=x]').click();
  assert.equal(await at('[data-scale-mode]').innerText(),'Manual missed');
  await at('[data-scale-full]').click();
  assert.equal((await ticks()).filter(s => parseFloat(s) === 100).length,2);
  assert.equal(await hits(), n);
  await fill('x','90','91');
  assert.ok(await at('[data-scale-note]').isVisible());
  await at('[data-scale-reset]').click();
  assert.deepEqual(await ticks(),limits);
  assert.equal(await hits(),n);
  await fill('x','0','10');
  const caption = page.locator('#experimentChartData .lc-data-table caption');
  if (demo === 'genai') assert.match(await caption.textContent(), /of the panel/);
  await root.locator('[data-trade-who]').nth(1).click();
  if (demo === 'genai') assert.doesNotMatch(await caption.textContent(), /of the panel/);
  assert.equal(await at('[data-scale-mode]').innerText(),'Auto');
  await at('.audit-ranges summary').click();
  await checkWidth(panel);
}

// Run 13 is a validation example with two mistakes and several undecided votes.
async function checkDigits(page, view, scope) {
  await page.goto(origin + '/web/?archive=1&demo=mnist&run=exp-20261220T210144-9cc0f1#' + view);
  if (view==='lab-history' && !await page.locator('#runTimeline').evaluate(el=>el.open)) await page.locator('#runTimeline > summary').click();
  const chart = page.locator(scope);
  const matrix = chart.locator('.digit-matrix');
  const grid = matrix.locator('.dm-grid');
  const step = k => matrix.locator('[data-story-step="' + k + '"]');
  async function check(correct, wrong, undecided, eightAsSix = 1) {
    await matrix.locator('[data-dm-correct]').filter({hasText: new RegExp('^\\s*' + correct + '\\s*$')}).waitFor();
    const counts = await Promise.all(['correct', 'wrong', 'undecided'].map(async key =>
      Number(await matrix.locator('[data-dm-' + key + ']').textContent())));
    assert.deepEqual(counts, [correct, wrong, undecided]);
    const cells = await grid.locator('tbody td').evaluateAll(elements => elements.map(e => [
      e.dataset.true, e.dataset.pred, Number(e.dataset.count)
    ]));
    assert.equal(cells.length, 100);
    assert.ok(await grid.evaluate(el => el.tBodies[0].offsetWidth >= el.clientWidth * .96),
      'Digit columns should fill the matrix even on a phone');
    let diagonal = 0, errors = 0;
    cells.forEach(([truth, prediction, count], index) => {
      assert.equal(truth, String(Math.floor(index / 10)));
      assert.equal(prediction, String(index % 10));
      assert.ok(Number.isInteger(count) && count >= 0);
      if (truth === prediction) diagonal += count;
      else errors += count;
    });
    assert.deepEqual([diagonal, errors, 100 - diagonal - errors], counts);
    assert.equal(cells[17][2], 1, 'one 1 read as 7');
    assert.equal(cells[86][2], eightAsSix, '8 read as 6');
  }
  await check(90, 2, 8);
  await step(0).click();
  await check(89, 2, 9);
  await step(3).click();
  await check(90, 2, 8);
  await chart.locator('[data-trade-who="google/gemini-3.1-flash-lite"]').click();
  await check(95, 5, 0, 2);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  console.log(view, 'MNIST first readings, undecided votes and digit pairs passed');
}

(async () => {
  const engine = process.env.RUSH_BROWSER || 'chromium';
  assert.ok(['chromium', 'webkit'].includes(engine));
  const browser = await playwright[engine].launch();
  try {
    for (const width of [390, 430, 1440]) {
      for (const demo of ['mnist', 'genai']) {
        await preview(browser, width, page => selectNodes(page, demo, width));
      }
    }
    for (const width of [390, 320, 1440]) {
      // Give each dataset a page. Navigating over pending reads can cause
      // WebKit to report the cancelled responses as access control failures.
      for (const [demo, view, scope] of [['genai', 'loop', '#experimentTrade'], ['mnist', 'lab-history', '#labAudit']]) {
        await preview(browser, width, page => adjustAxes(page, width, demo, view, scope));
      }
      for (const [view, scope] of [['loop', '#experimentTrade'], ['lab-history', '#labAudit']]) {
        await preview(browser, width, page => checkDigits(page, view, scope));
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
