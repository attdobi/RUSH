// Browser check that Run and Summary open on the newest agreed experiment, whichever answer of the
// server arrives first. A side test (a dearer model labels) is newer here and answers sooner. The page
// used to open on it.
// The stored answers of one run can be over 10 MB. Every page used to ask for two such files, now only Summary
// asks for the one that it shows, when it is opened. Its table then stays as it is, with its photos and the rows
// that a reader has opened, when the list of runs comes in again.
// Run against a local server. The runs and studies are made up here, and every request other than a GET
// to this server is refused.
//   RUSH_BASE_URL=http://127.0.0.1:8876 node tests/first-run-opened.cjs
'use strict';
const assert = require('node:assert/strict');
let playwright;
try { playwright = require('playwright'); }
catch { playwright = require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }

const origin = new URL(process.env.RUSH_BASE_URL || 'http://127.0.0.1:8876').origin;
assert.match(origin, /^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?$/);

const AREA = 'Generative_AI', AGREED = 'exp-20261223T060658-aaaaaa', SIDE = 'exp-20261223T142607-bbbbbb';
const study = (id, learner, run, hour) => ({
  study_id: `study-20261223T${hour}0000-${id}`, study: id, title: id, status: 'completed', learner,
  started_at: `2026-12-23T${hour}:00:00Z`, results: [], cost_usd: 1,
  steps: [{ id: 'graph', kind: 'graph', area: AREA, status: 'completed', run_id: run, records: [{ kind: 'graph', id: run }], cost_usd: 1,
    growth: { kept: 1, steps: 5, learned: ['A rule'], before: { [learner]: { right: 90, n: 100 } }, after: { [learner]: { right: 95, n: 100 } } } }]
});
const studies = { running: null, day: { spent_usd: 0, limit_usd: 60, reserved_usd: 0 }, studies: [], records: [
  study('side-test', 'anthropic/claude-sonnet-5-6-low', SIDE, '14'), study('agreed', 'anthropic/claude-haiku-5-5-low', AGREED, '06')] };
const run = (id, number) => ({ experiment_id: id, area: AREA, run_number: number, status: 'completed', base_version: 'v0.0', batch_n: 40, k_max: 5,
  cycles_done: 5, accepted: 1, started_at: '2026-12-23T06:06:58Z', cost_usd_total: 1, cycles: [] });
const runs = [run(SIDE, 2), run(AGREED, 1)];
const PIXEL = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==', 'base64');

(async () => {
  const browser = await playwright.chromium.launch();
  try {
    for (const [name, slow] of [['studies', '/api/studies'], ['runs', '/api/experiments'], ['nothing', '']]) {
      for (const [view, field] of [['summary', '#summaryRunSelect'], ['loop', '#experimentSelect']]) {
        const page = await (await browser.newContext({ viewport: { width: 1366, height: 900 } })).newPage();
        const asked = [];
        await page.route('**/*', async (route) => {
          const request = route.request(), url = new URL(request.url());
          if (request.method() !== 'GET' || url.origin !== origin) return route.abort();
          // Every answer needs the time that it takes over a network, and one of them a good deal more.
          await new Promise((resolve) => setTimeout(resolve, slow && url.pathname === slow ? 900 : 80));
          const json = (body) => route.fulfill({ contentType: 'application/json', body: JSON.stringify(body) });
          if (url.pathname === '/api/studies') return json(studies);
          if (url.pathname === '/api/experiments') return json({ experiments: runs });
          const id = url.pathname.match(/^\/api\/experiments\/([^/]+)$/)?.[1];
          if (id) { asked.push(id); return json(runs.find((r) => r.experiment_id === id) || {}); }
          return route.continue();
        });
        await page.goto(`${origin}/web/?demo=genai#${view}`, { waitUntil: 'load' });
        await page.waitForFunction((sel) => document.querySelector(sel)?.value, field, { timeout: 15000 });
        await page.waitForTimeout(1500);
        const opened = await page.evaluate((sel) => document.querySelector(sel).value, field);
        assert.equal(opened, AGREED, `#${view} with slow ${name} opened ${opened === SIDE ? 'the side test' : opened}`);
        console.log(`#${view}, slow ${name}: opens on the agreed experiment (asked for ${asked.length})`);
        await page.close();
      }
    }

    // The last iteration was stopped, so it names no image, but it still names the pass it had read.
    const read = { ...run(AGREED, 1), cycles: [{ k: 0, status: 'baseline', test_run_id: 'start' },
      { k: 1, status: 'stopped', train_run_id: 'pass', train_ids: ['a'] }] };
    const answers = { records: [{ image_id: 'a', repo_rel_path: 'data/images/genai-classification/study-1000/a.png', sme_truth: 'gen_ai', misalignment_type: 'all_agree', severity: 'low',
      votes: [{ labeler_id: 'j', model_id: 'anthropic/claude-haiku-5-5-low', label: 'gen_ai', confidence: 0.9 }] }] };
    for (const [view, picked] of [['about', ''], ['lab', `&run=${AGREED}`], ['loop', ''], ['findings', ''], ['summary', '']]) {
      const page = await (await browser.newContext({ viewport: { width: 1366, height: 900 } })).newPage();
      const asked = [];
      await page.route('**/*', async (route) => {
        const request = route.request(), url = new URL(request.url());
        if (request.method() !== 'GET' || url.origin !== origin) return route.abort();
        const json = (body) => route.fulfill({ contentType: 'application/json', body: JSON.stringify(body) });
        if (url.pathname === '/api/studies') return json(studies);
        if (url.pathname === '/api/experiments') return json({ experiments: [read] });
        if (url.pathname === `/api/experiments/${AGREED}`) return json(read);
        const file = url.pathname.match(/^\/data\/runs\/([^/]+)\/scoring\/misalignment\.json$/)?.[1];
        if (file) { asked.push(file); return json(answers); }
        if (url.pathname.endsWith('/study-1000/a.png')) return route.fulfill({ contentType: 'image/png', headers: { 'Cache-Control': 'no-store' }, body: PIXEL });
        return route.continue();
      });
      await page.goto(`${origin}/web/?demo=genai${picked}#${view}`, { waitUntil: 'load' });
      await page.waitForFunction(() => window.rushRunContext?.state === 'ready');
      await page.waitForTimeout(1500);
      assert.deepEqual(asked, view === 'summary' ? ['start'] : [], `#${view} asked for the answers of ${asked}`);
      await page.evaluate(() => { location.hash = '#summary'; });
      await page.locator('#summaryTable tbody tr').first().waitFor({ timeout: 15000 });
      const details = page.locator('.experiment-detail-toggle[data-image]'), photo = page.locator('.result-thumb img');
      await photo.evaluate((img) => { img.first = true; });
      await details.click();
      await page.evaluate(() => window.rushApiLoadCatalog());
      await page.waitForTimeout(500);
      assert.equal(await details.getAttribute('aria-expanded'), 'true', 'the row that was opened closed again');
      assert.ok(await photo.evaluate((img) => img.first && img.naturalWidth), 'the photo was drawn again');
      assert.deepEqual(asked, ['start'], `Summary, opened from #${view}, asked for ${asked}`);
      await page.locator('#summaryRefresh').click();
      await page.waitForTimeout(500);
      assert.deepEqual(asked, ['start', 'start'], 'Refresh does not ask again');
      assert.equal(await page.locator('#summaryTable tbody tr').count(), 1);
      console.log(`#${view}: large files only when Summary is open`);
      await page.close();
    }
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
