// Run against the local branch preview. Never start a job or contact an external origin.
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
let playwright;
try { playwright = require('playwright'); }
catch { playwright = require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }

const origin = 'http://127.0.0.1:8876';
const readApi = /^\/api\/(?:health|build-id|area-stats|jobs|thumbnail|adjudication|runs(?:\/[^/]+\/status)?|experiments(?:\/exp-[^/]+)?|policy\/(?:versions|graph|render|proposals(?:\/[^/]+)?))$/;
const output = process.env.SCREENSHOT_DIR;
if (output) assert.ok(path.relative(__dirname, output).startsWith('..' + path.sep));

async function checkDataset(page, demo, label, other, source) {
  const at = selector => page.locator(selector);
  const shot = name => output && page.screenshot({
    path: path.join(output, 'lab-' + demo + '-' + name + '.png'), animations: 'disabled'
  });
  const outcome = async expected => assert.equal(await at('#labResult strong').textContent(), expected);
  const main = at('#viewSwitcher [data-view="prompt-lab"]');
  await at('body[data-rush-demo="' + demo + '"].view-prompt-lab #labTree').waitFor();
  assert.equal(await main.getAttribute('aria-pressed'), 'true');
  assert.equal(await at('#policyEvolution').isVisible(), false);
  await outcome(label);
  await at('[data-lab-source="' + source + '"]').waitFor();
  await shot('tree');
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

  await at('.lab-training summary').click();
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
  await at('.lab-training summary').click();

  await at('#viewSwitcher [data-view="loop"]').click();
  if (demo === 'genai') {
    const ledgerLink = at('.experiment-kg-link').first();
    const cycle = await ledgerLink.getAttribute('data-cycle');
    const version = await ledgerLink.getAttribute('data-version');
    await ledgerLink.click();
    await at('#policyGraphSvg[aria-label="Policy graph ' + version + '"]').waitFor();
    assert.equal(await at('.experiment-kg-chip--active').getAttribute('data-kg-k'), cycle);
    assert.ok((await at('#labChangesTitle').innerText()).includes(version));
    await at('.lab-history a').click();
  }
  await at('.run-jumps [href="#policyEvolution"]').click();
  await at('body.view-prompt-lab #policyGraphSvg').waitFor();
  assert.equal(await at('#labTree').isVisible(), false);
  const picker = at('#policyGraphVersion');
  await shot('map');
  const term = demo === 'genai' ? 'photo_editing' : 'digit.4';
  await at('#netSearch').fill(term);
  assert.equal(await at('.net-index [data-node-id]').count(), 1);
  await at('#netSearch').press('Enter');
  await at('.net-source summary').click();
  assert.ok((await at('.net-source pre').textContent()).includes(source));
  await at('#netTrace').click();
  const targetId = demo === 'genai' ? 'GA.provenance.synthetic_disclosure' : 'MD.digit.9';
  await at('#netEnd').selectOption(targetId);
  assert.ok(await at('.net-path').count() > 0);
  assert.match(await at('.net-trace').innerText(), /Shortest path/);
  assert.ok((await at('.net-trace h3').textContent()).endsWith(await picker.inputValue()));
  await shot('trace');
  await at('#netClose').click();
  await at('#policyGraphClear').click();
  await at('.net-legend [data-kind="root"]').click();
  assert.equal(await at('.net-index [data-node-id]').count(), 1);
  await at('.net-legend [data-kind="root"]').click();
  await at('#netType').selectOption('confused_with');
  assert.equal(await at('.net-wires path:not([data-rel="confused_with"])').count(), 0);
  await at('#netType').selectOption('');
  await at('#netExpand').click();
  await at('#netExpand[aria-label="Exit expanded graph"]').waitFor();
  await at('[data-scale="1.3"]').click();
  await at('[data-scale="reset"]').click();
  await at('.net-node[data-id="' + source + '"]').focus();
  await page.keyboard.press('Enter');
  await at('#policyGraphClear').click();
  await at('#netExpand').click();
  await at('#netExpand[aria-label="Expand graph"]').waitFor();
  const version = await picker.inputValue() === 'v0.1' ? 'v0.2' : 'v0.1';
  await picker.selectOption(version);
  await at('#policyGraphSvg[aria-label="Policy graph ' + version + '"]').waitFor();
  assert.equal(await at('#labViewing').isVisible(), version !== await at('#experimentKgCycles').getAttribute('data-version'));
  await at('#policyGraphPanel [data-node-id]').first().click();
  await at('#policyGraphClear').click();
  await at('.lab-head [href="#prompt-lab"]').click();
  await at('#labGuides').getByText('Related guidelines · ' + version, {exact: true}).waitFor();
  await at('[data-lab-source="' + source + '"]').click();
  await at('#policyNodeMarkdown > :not(.muted)').first().waitFor();
  assert.equal(await at('#policyNodePicker').inputValue(), source);
  assert.equal(await picker.inputValue(), version);
  await shot('source');
  await at('#policyGraphPanel details.lab-group summary').click();
  const neighbor = at('#policyGraphPanel details.lab-group button').first();
  const target = await neighbor.getAttribute('data-node-id');
  await neighbor.click();
  assert.equal(await at('#policyNodePicker').inputValue(), target);
  await at('#netBack').click();
  assert.equal(await at('#policyNodePicker').inputValue(), source);
  await page.goBack();
  await at('#labTree').waitFor();
  await at('#themeToggle').click();
  await at('html[data-theme="light"]').waitFor();
  await shot('light');
  await at('#themeToggle').click();
  await at('#viewSwitcher [data-view="about"]').click();
  await at('body.view-about').waitFor();
  await page.goBack();
  await at('body.view-prompt-lab #labTree').waitFor();
  assert.equal(await at('#experimentAllowSpend').isChecked(), false);
  console.log(demo, 'tree, refit, graph, source, themes and history passed');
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
    await page.goto(origin + '/?demo=genai#prompt-lab');
    await checkDataset(page, 'genai', 'Camera photo', 'AI-generated', 'GA.boundary.photo_editing');
    await page.locator('#demoSelector').selectOption('mnist');
    await checkDataset(page, 'mnist', 'Digit 4', 'Digit 9', 'MD.digit.4');
    // Hold back one response while the reviewer switches to a different version.
    await page.goto(origin + '/?demo=genai#policyEvolution');
    await page.locator('#experimentKgCycles .experiment-kg-chip').first().waitFor();
    await page.locator('#policyGraphSvg').waitFor();
    let resume;
    const pause = new Promise(done => { resume = done; });
    await page.route('**/api/policy/graph?*version=v0.1', async route => {
      await pause;
      await route.fallback();
    });
    const delayed = page.waitForRequest(/policy\/graph.*version=v0\.1$/);
    await page.selectOption('#policyGraphVersion', 'v0.1');
    await delayed;
    await page.selectOption('#policyGraphVersion', 'v0.2');
    await page.locator('#policyGraphSvg[aria-label="Policy graph v0.2"]').waitFor();
    const late = page.waitForResponse(/policy\/graph.*version=v0\.1$/);
    resume();
    await (await late).finished();
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
    assert.equal(await page.evaluate(() => window.rushPolicyGraphInfo().version), 'v0.2');
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
