// Browser check of the learning sandbox in the Prompt lab, and of the graph pieces that came with it.
// From the Prompt Lab prototype's test of the same name, rewritten for the merged page: the sandbox
// is a part of Details (#lab-sandbox, and the prototype's #prompt-lab), and the graph is this
// branch's own. Run against a local server. It never starts a job or contacts another origin.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/prompt-lab.cjs
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
let playwright;
try { playwright = require('playwright'); }
catch { playwright = require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);
const readApi = /^\/api\/(?:health|build-id|studies|area-stats|jobs|thumbnail|adjudication|runs(?:\/[^/]+\/status)?|experiments(?:\/exp-[^/]+(?:\/images)?)?|tree-experiments(?:\/texp-[^/]+(?:\/images(?:\/[tk]\d+)?)?)?|tree-forests(?:\/fexp-[^/]+)?|policy\/(?:versions|graph|images|render|proposals(?:\/[^/]+)?))$/;
const output = process.env.SCREENSHOT_DIR;
if (output) assert.ok(path.relative(__dirname, output).startsWith('..' + path.sep));

async function checkDataset(page, demo, label, other, source) {
  const at = selector => page.locator(selector);
  const shot = name => output && page.screenshot({
    path: path.join(output, 'lab-' + demo + '-' + name + '.png'), animations: 'disabled'
  });
  const outcome = async expected => assert.equal(await at('#labResult strong').textContent(), expected);
  await at('body[data-rush-demo="' + demo + '"].view-lab #lab-sandbox:not([hidden]) #labDiagram .lab-node').first().waitFor();
  assert.equal(await at('#viewSwitcher [data-view="lab"]').getAttribute('aria-pressed'), 'true');
  assert.equal(await at('#labDetails').getAttribute('aria-pressed'), 'true', 'The sandbox is a part of Details');
  assert.equal(await at('#labParts [data-policy-mode="sandbox"]').getAttribute('aria-pressed'), 'true');
  assert.equal(await at('.policy-graph-block').isVisible(), false);
  assert.ok(await at('#lab-sandbox .lab-sandbox-banner').isVisible(), 'The sandbox says its examples are synthetic');
  await outcome(label);
  await at('[data-lab-source="' + source + '"]').waitFor();
  await shot('tree');

  // A node opens its label counts. The root holds all twelve examples, the last leaf two.
  await at('[data-lab-inspect="root"]').click();
  assert.equal(await at('#labInspect .lab-stripe i').count(), 12);
  assert.match(await at('#labInspect').innerText(), /Split gain/);
  await page.keyboard.press('Escape');
  await at('[data-lab-inspect="NN"]').click();
  assert.equal(await at('#labInspect .lab-stripe i').count(), 2);
  await shot('leaf');
  await at('#labFollow').click();
  await outcome('Review');
  await at('#labReset').click();
  await outcome(label);

  // An unknown answer on the path sends the case to review, and it is not read as No.
  await at('[name="lab-0"][value="2"]').check();
  await outcome('Review');
  assert.match(await at('#labResult').innerText(), /unknown/i);
  assert.ok(await at('[name="lab-1"]').first().isDisabled());
  await at(demo === 'mnist' ? '[data-lab-path="YN"]' : '[data-lab-path="Y"]').click();
  await outcome(other);
  await at('#labReset').click();
  await outcome(label);
  await at('#labDepth').selectOption('1');
  await outcome('Review');
  assert.ok(await at('[name="lab-1"]').first().isDisabled());
  await at('#labDepth').selectOption('2');
  await outcome(label);

  // One changed training label refits the tree. The changed answer pair can be replayed.
  await at('#lab-sandbox .lab-training > summary').click();
  const count = at('[data-lab-count="2"]');
  await count.selectOption('1');
  assert.equal(await at('#labOther2').textContent(), '3');
  await outcome('Review');
  assert.ok((await at('#labResult').innerText()).includes(label));
  const changed = at('[data-lab-replay="2"]');
  await changed.waitFor();
  await at('[name="lab-0"][value="2"]').check();
  await changed.click();
  await outcome('Review');
  assert.match(await at('#labResult').innerText(), /No → Yes/);
  await at('#labRestore').click();
  assert.equal(await at('[data-lab-replay]').count(), 0);
  assert.equal(await count.inputValue(), '0');
  await outcome(label);
  await at('#lab-sandbox .lab-training > summary').click();

  // A related guideline opens in the knowledge graph part, on the version the lab has loaded.
  const version = await at('#policyGraphVersion').inputValue();
  await at('#labGuides').getByText('Related guidelines · ' + version, {exact: true}).waitFor();
  await at('[data-lab-source="' + source + '"]').click();
  await at('#policyGraphPanel[data-node-id="' + source + '"] #policyNodeMarkdown > :not(.muted)').first().waitFor();
  assert.equal(await at('#policyMode [data-policy-mode="graph"]').getAttribute('aria-pressed'), 'true');
  assert.equal(await at('#lab-sandbox').isVisible(), false);
  assert.equal(await at('#policyNodePicker').inputValue(), source);
  assert.equal(await at('#policyGraphVersion').inputValue(), version);
  await shot('source');

  // The record keeps the file's front matter as written, and Back walks the trail of guidelines.
  await at('#policyNodeRecord details[data-fold="file"] > summary').click();
  assert.ok((await at('#policyNodeRecord .pgx-raw').textContent()).includes('id: ' + source));
  await at('#policyNodeRecord details[data-fold="links"] > summary').click();
  const neighbor = at('#policyNodeRecord .pgx-conn [data-node-id]').first();
  const target = await neighbor.getAttribute('data-node-id');
  await neighbor.click();
  await at('#policyGraphPanel[data-node-id="' + target + '"]').waitFor();
  await at('#pgxBack').click();
  await at('#policyGraphPanel[data-node-id="' + source + '"]').waitFor();
  assert.equal(await at('#pgxBack').count(), 0);

  // A traced path names the recorded relationship on each step.
  const farId = demo === 'genai' ? 'GA.provenance.synthetic_disclosure' : 'MD.digit.9';
  await at('#pgxPathTo').selectOption(farId);
  await at('.pgx-path .pgx-path-link').first().waitFor();
  assert.match(await at('.pgx-path').innerText(), /Path · \d+ links?/i);
  assert.ok((await at('.pgx-path-link').first().getAttribute('title')).length > 0);
  await shot('trace');
  await at('#pgxPathClear').click();
  await at('#policyGraphClear').click();

  // Back in the browser returns to the sandbox, in both themes.
  await page.goBack();
  await at('#lab-sandbox:not([hidden]) #labDiagram .lab-node').first().waitFor();
  await at('#themeToggle').click();
  await at('html[data-theme="dark"]').waitFor();
  await shot('dark');
  await at('#themeToggle').click();
  await at('html[data-theme="light"]').waitFor();

  // A ledger's "View vX" opens the graph on that version with its own cycle selected.
  // Only where the open run has an accepted cycle (a clone has recorded runs for MNIST only).
  await at('#viewSwitcher [data-view="loop"]').click();
  await at('body.view-loop').waitFor();
  await page.waitForTimeout(1500);
  if (await at('.experiment-kg-link').count()) {
    // The ledger is in the closed block of run records.
    await at('#previousRunRecords').evaluate(block => { block.open = true; });
    const ledgerLink = at('.experiment-kg-link').first();
    const cycle = await ledgerLink.getAttribute('data-cycle');
    const linked = await ledgerLink.getAttribute('data-version');
    await ledgerLink.click();
    await at('body.view-lab .policy-graph-block').waitFor();
    await page.waitForFunction(v => window.rushPolicyGraph.version === v, linked);
    assert.equal(await at('.experiment-kg-chip--active').getAttribute('data-kg-k'), cycle);
    assert.equal(await at('#policyGraphVersion').inputValue(), linked);
    console.log(demo, '"View ' + linked + '" selected cycle', cycle);

    // The graph rings what that cycle changed, and "Trace this change" opens its audit trail.
    const trace = at('#policyGraphNote .grow-trace');
    assert.equal(await trace.getAttribute('data-trace'), cycle, 'The line under the graph names the cycle that made ' + linked);
    assert.ok(await at('#policyGraphSvg g.policy-node[class*="is-grown-"]').count() >= 1, 'The graph rings the guidelines the cycle changed');
    await trace.click();
    await at('#lab-history:not([hidden]) #labAudit .audit-case').waitFor();
    assert.equal(await at('#labAudit .audit-col[aria-pressed="true"]').getAttribute('data-audit-k'), cycle);
    assert.equal(await at('#labAudit .audit-col').count(), await at('#experimentKgCycles .experiment-kg-chip').count());
    for (const step of ['batch', 'evidence', 'edit', 'gate', 'effect', 'record']) {
      assert.ok(await at('#labAudit .audit-step--' + step).isVisible(), 'The case file has the ' + step + ' step');
    }
    // The missed against false positives plot has one point per kept step and per scored candidate,
    // and a point picks its cycle.
    await at('#labAudit .audit-trade-svg .audit-hit').first().waitFor();
    const hits = await at('#labAudit .audit-trade-svg .audit-hit').count();
    assert.ok(hits >= 2, 'The plot has a point for the start and each kept step');
    // Centre it first: the sticky top bar covers a point scrolled to the very top.
    await page.evaluate(() => document.querySelector('#labAudit .audit-trade-svg .audit-hit[data-trade-k="0"]').scrollIntoView({ block: 'center' }));
    await at('#labAudit .audit-trade-svg .audit-hit[data-trade-k="0"]').click();
    await page.waitForFunction(() => document.querySelector('#labAudit .audit-col[aria-pressed="true"]')?.dataset.auditK === '0');
    // The story beside the plot tells the picked cycle; hovering another point shows that one.
    assert.match(await at('#labAudit .audit-story').innerText(), /Start[\s\S]*Missed[\s\S]*False positives/);
    await at('#labAudit .audit-col[data-audit-k="' + cycle + '"]').click();
    await page.waitForFunction((k) => document.querySelector('#labAudit .audit-story-head b')?.textContent === 'Iteration ' + k, cycle);
    await at('#labAudit .audit-trade-svg .audit-hit[data-trade-k="0"]').hover();
    await page.waitForFunction(() => document.querySelector('#labAudit .audit-story-head b')?.textContent === 'Start');
    console.log(demo, 'missed against false positives:', hits, 'points, a point picks its cycle and the story follows');
    await at('#labAudit [data-audit-anchors] .experiment-anchor-card, #labAudit [data-audit-anchors] .hint').first().waitFor();
    await at('#labAudit [data-audit-diff] > summary').click();
    await at('#labAudit .audit-diff-body .experiment-diff-block, #labAudit .audit-diff-body .hint:not(:first-child), #labAudit .audit-diff-body code').first().waitFor();
    // Arrow keys move along the cycles, and the graph follows the picked cycle.
    await at('#labAudit .audit-col[aria-pressed="true"]').focus();
    await page.keyboard.press('Home');
    await page.waitForFunction(() => document.querySelector('#labAudit .audit-col')?.getAttribute('aria-pressed') === 'true');
    assert.equal(await page.evaluate(() => document.activeElement?.dataset.auditK), '0');
    // A guideline the cycle edited lists the run's changes to it in its details, each a way back here.
    const edited = await page.evaluate(k => {
      const c = window.rushRunAudit.run().cycles.find(item => String(item.k) === k);
      return String((c.edit_summary || []).find(e => e.change !== 'removed')?.path || '').replace(/\.md$/, '');
    }, cycle);
    await at('#labAudit .audit-col[data-audit-k="' + cycle + '"]').click();
    await at('#labAudit [data-audit-node="' + edited + '"]').click();
    await at('body.view-lab .policy-graph-block').waitFor();
    // A graph of labeled digits opens a card of its own, which leads to the rule's whole record.
    if (await at('#policyGraphPanel [data-whole-record]').count()) await at('#policyGraphPanel [data-whole-record]').click();
    // Play and the guideline's history follow the run's own versions, not every version of the area.
    const path = await page.evaluate(() => window.rushPolicyGraph.lineageFor()?.versions || null);
    if (path) {
      assert.equal(await at('#policyGraphPlay').isVisible(), path.length > 1, 'Only a growth with steps can be played');
      if (!(await at('#policyNodeRecord details[data-fold="history"][open]').count())) await at('#policyNodeRecord details[data-fold="history"] > summary').click();
      await at('#policyNodeRecord .pgx-along').waitFor();
      const listed = (await at('#policyNodeRecord .pgx-history .pgx-version').allInnerTexts()).map(v => v.trim());
      assert.ok(listed.length && listed.every(v => path.includes(v)), "The history lists only the run's versions: " + listed.join(', '));
      console.log(demo, 'history along the run:', path.join(', '), '| this guideline:', listed.join(', '));
    }
    await at('#policyNodeRecord [data-fold="trail"][open] [data-trail-k="' + cycle + '"]').waitFor();
    await at('#policyNodeRecord [data-trail-k="' + cycle + '"]').click();
    await page.waitForFunction(k => document.querySelector('#labAudit .audit-col[aria-pressed="true"]')?.dataset.auditK === k, cycle);
    await shot('audit');
    console.log(demo, 'audit trail: trace from the graph, six steps, diff, keys, guideline trail back to the cycle');
  }
  assert.equal(await at('#experimentAllowSpend').isChecked(), false);
  console.log(demo, 'tree, refit, replay, related guideline, record trail, path and themes passed');
}

(async () => {
  const browser = await playwright.chromium.launch({headless: true});
  try {
    const ctx = await browser.newContext({serviceWorkers: 'block', reducedMotion: 'reduce', viewport: {width:1440,height:950}});
    const errors = [];
    await ctx.route('**/*', route => {
      const req = route.request(), url = new URL(req.url());
      if (req.method() === 'GET' && url.origin === origin &&
          (!url.pathname.startsWith('/api/') || readApi.test(url.pathname))) return route.continue();
      errors.push('Blocked ' + req.method() + ' ' + url.pathname);
      return route.abort();
    });
    const page = await ctx.newPage();
    page.setDefaultTimeout(15000);
    page.on('pageerror', err => errors.push(err.message));
    // The prototype's address still opens the sandbox.
    await page.goto(origin + '/web/?archive=1&demo=genai#prompt-lab');
    await checkDataset(page, 'genai', 'Camera photo', 'AI-generated', 'GA.boundary.photo_editing');
    await page.goto(origin + '/web/?archive=1&demo=mnist#lab-sandbox');
    await checkDataset(page, 'mnist', 'Digit 4', 'Digit 9', 'MD.digit.4');

    // Hold back one graph response while the reader switches to another version. The late one must not be drawn.
    await page.goto(origin + '/web/?archive=1&demo=genai#lab');
    await page.locator('#policyGraphSvg g.policy-node').first().waitFor();
    let resume;
    const pause = new Promise(done => { resume = done; });
    const held = /\/api\/policy\/graph\?(?:.*&)?version=v0\.1(?:&|$)/;
    await page.route(held, async route => {
      await pause;
      await route.fallback();
    });
    const delayed = page.waitForRequest(held);
    await page.selectOption('#policyGraphVersion', 'v0.1');
    await delayed;
    await page.selectOption('#policyGraphVersion', 'v0.2');
    await page.waitForFunction(() => window.rushPolicyGraph.version === 'v0.2' && window.rushPolicyGraph.payload?.version === 'v0.2');
    const late = page.waitForResponse(held);
    resume();
    await (await late).finished();
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    assert.equal(await page.evaluate(() => window.rushPolicyGraph.payload.version), 'v0.2');
    assert.equal(await page.locator('#policyGraphVersion').inputValue(), 'v0.2');
    console.log('a late graph response for another version is not drawn');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
