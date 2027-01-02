// node smoke.cjs http://127.0.0.1:8876 <screenshot-folder-prefix>
// Open the UI only. No model providers, writes, or experiment launches.
'use strict';
const assert = require('node:assert/strict');
// Use the Mac mini's cached Playwright when it exists, otherwise whichever one Node can resolve.
function loadPlaywright() {
  try { return require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }
  catch { return require('playwright'); }
}
const { chromium } = loadPlaywright();
const [, , base, prefix] = process.argv;
assert.ok(base && prefix, 'Usage: node smoke.cjs BASE_URL SCREENSHOT_PREFIX');
const origin = new URL(base).origin;
assert.match(origin, /^https?:\/\/(?:localhost|127\.0\.0\.1|rush\.attiladobi\.com)(?::\d+)?$/);
const readApi = /^\/api\/(?:health|build-id|studies|area-stats|jobs|thumbnail|adjudication|runs(?:\/[^/]+\/status)?|experiments(?:\/exp-[^/]+(?:\/images)?)?|tree-experiments(?:\/texp-[^/]+(?:\/images(?:\/[tk]\d+)?)?)?|tree-forests(?:\/fexp-[^/]+)?|policy\/(?:versions|graph|images|render|proposals(?:\/[^/]+)?))$/;
// A fresh clone has no run outputs and no photos. RUSH_SMOKE_NO_RUN_DATA=1 treats every missing one as optional.
const optional = process.env.RUSH_SMOKE_NO_RUN_DATA ? /^\/data\/(?:runs|images)\// : /^\/data\/runs\/[^/]+\/(?:cascade\.json|errors\.jsonl)$/;
const beacon = url => url.hostname === 'static.cloudflareinsights.com' && url.pathname.startsWith('/beacon.min.js');

async function testScreen(browser, width, height) {
  const ctx = await browser.newContext({
    viewport: {width,height}, isMobile: width < 600, hasTouch: width < 600,
    serviceWorkers: 'block', deviceScaleFactor: 1, reducedMotion: 'reduce'
  });
  const problems = new Set();
  const missing = new Set();
  const blocked = new WeakSet();
  await ctx.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    if (request.method() !== 'GET' || url.origin !== origin ||
        (url.pathname.startsWith('/api/') && !readApi.test(url.pathname))) {
      blocked.add(request);
      if (!beacon(url)) problems.add('Blocked ' + request.method() + ' ' + url.pathname);
      return route.abort();
    }
    return route.continue();
  });
  const page = await ctx.newPage();
  page.setDefaultTimeout(15000);
  page.on('pageerror', err => problems.add('Script error ' + err.message));
  page.on('requestfailed', req => {
    const why = req.failure()?.errorText;
    if (why !== 'net::ERR_ABORTED' && !blocked.has(req)) problems.add(why + ' ' + new URL(req.url()).pathname);
  });
  page.on('response', res => {
    if (res.status() < 400) return;
    const pathname = new URL(res.url()).pathname;
    if (res.status() === 404 && optional.test(pathname)) missing.add(pathname);
    else problems.add(res.status() + ' ' + pathname);
  });
  const at = selector => page.locator(selector);
  const shot = name => page.screenshot({path: prefix + '-' + width + '-' + name + '.png', animations:'disabled'});
  const fit = async label => {
    await page.evaluate(() => document.fonts.ready.then(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())))));
    const [actual, viewport] = await page.evaluate(() => [document.documentElement.scrollWidth, window.innerWidth]);
    if (actual > viewport + 1 || viewport > width + 1) problems.add(label + ' width ' + actual + '/' + viewport + '/' + width);
  };
  const go = async path => {
    const response = await page.goto(origin + path, {waitUntil: 'load', timeout: 30000});
    if (response) assert.equal(response.status(), 200);
    await at('body.rush-api-available').waitFor();
  };
  const checkTheme = theme => at('html[data-theme="' + theme + '"]').waitFor({state:'attached'});
  const changeTheme = async theme => {
    await at('#themeToggle').click();
    await checkTheme(theme);
    await fit(theme);
  };
  // The menu has four views, and a fifth entry that leads to the page with every model. Findings, Summary,
  // Review and Benchmarks are the four pages under Results (it opens on Findings), and the row that switches
  // between them shows on those pages only.
  const RESULTS = ['findings','summary','adjudicate','benchmarks'];
  const view = async name => {
    const under = RESULTS.includes(name);
    const top = at('#viewSwitcher [data-view="' + (under ? 'findings' : name) + '"]');
    if (!under || !(await at('#resultsNav').isVisible())) await top.click();
    const choice = under ? at('#resultsNav [data-view-link="' + name + '"]') : top;
    if (under) {
      await choice.click();
      assert.equal(await top.getAttribute('aria-pressed'), 'true', 'Results stays pressed on ' + name);
    }
    // The Prompt lab is the policy block of the Run section, shown on its own.
    await at(name === 'lab' ? 'body.view-lab #policyEvolution' : 'body.view-' + name + ' section[data-view="' + name + '"]').waitFor();
    assert.equal(await choice.getAttribute('aria-pressed'), 'true');
    assert.equal(await at('#resultsNav').isVisible(), under, 'The results row shows on the results pages only');
    const target = {findings:'#findings > :visible', summary:'#summaryTable > *', adjudicate:'#adjudicateSummary > *', benchmarks:'#benchmarksTable > *', loop:'#experimentStudyBatch:visible, .model-select-input:checked:visible', lab:'#labNothing:visible, #policyGraphSvg g.policy-node:visible', about:'.demo-action'}[name];
    await at(target).first().waitFor();
    await fit(name);
  };
  const checks = visible => at('#runTriggerModels .model-select-input' + (visible ? ':visible' : ':checked'))
    .evaluateAll(nodes => nodes.map(node => node.value).sort());
  const spendOff = async () => assert.equal(await at('#experimentAllowSpend').isChecked(), false);
  try {
    await go('/');
    // Light is the default. The switch in the header turns on the dark theme and the choice is kept.
    await checkTheme('light');
    assert.equal(await at('#viewSwitcher [data-view]').count(), 4, 'The menu has four views');
    assert.match(await at('#viewSwitcher > :last-child').getAttribute('href'), /^zero-shot\.html\?demo=(genai|mnist)$/, 'and a page of its own for every model out of the box');
    assert.equal(await at('.intro-main').getAttribute('href'), '#lab', 'The main button on the home page opens the Prompt lab');
    await at('body.view-about .demo-action').first().waitFor();
    assert.equal(await at('.demo-action').first().getAttribute('href'), 'https://judge-learning-loop.adobi.chatgpt.site/');
    console.log(width, 'build', await at('meta[name="build-id"]').getAttribute('content'));
    await fit('home');
    await shot('home');
    await page.keyboard.press('Tab');
    assert.ok(await page.evaluate(() => document.activeElement.matches('a, button, select, input, [tabindex]')));
    await at('#themeToggle').focus();
    await page.keyboard.press('Enter');
    await checkTheme('dark');
    await go('/web/?demo=genai#about');
    await checkTheme('dark');
    await fit('home dark');
    await shot('home-dark');
    await changeTheme('light');
    const examples = new Set();
    for (const dataset of ['genai','mnist']) {
      if (dataset === 'mnist') {
        await Promise.all([page.waitForURL(url => url.searchParams.get('demo') === dataset && url.hash === '#about'),
          at('.data-card[data-demo-id="mnist"]').click()]);
      }
      await at('body[data-rush-demo="' + dataset + '"]').waitFor();
      await checkTheme('light');
      // The switch in the bar and the cards of the Overview name the same dataset.
      assert.deepEqual(await at('[data-demo-id][aria-pressed="true"]').evaluateAll(all => all.map(one => one.dataset.demoId)), [dataset, dataset]);
      await at('a[href="#about-example"]:visible').first().click();
      await page.waitForURL(/#about-example$/);
      await at('#case-body').waitFor();
      examples.add(await at('#case-body').innerText());
      const stages = at('#about-example [data-step]');
      assert.equal(await stages.count(), 4);
      const seen = new Set();
      for (let i=0; i<4; i++) {
        assert.equal(await stages.nth(i).getAttribute('aria-pressed'), 'true');
        seen.add(await at('#case-body').innerText());
        await fit(dataset + ' step ' + i);
        if (!i) await shot(dataset + '-case');
        await at('#next-stage').click();
      }
      assert.equal(seen.size, 4);
      assert.equal(await stages.first().getAttribute('aria-pressed'), 'true');
      await page.goBack();
      await page.waitForURL(/#about$/);
      await at('body.view-about').waitFor();
      console.log(width, dataset, '4 stages, restart and Back passed');
    }
    assert.equal(examples.size, 2, 'Dataset switch should change the example');
    await go('/?demo=genai#about-prices');
    await at('#input-size').waitFor();
    const picks = await at('.prices tbody code').allTextContents();
    const core = ['anthropic/claude-haiku-5-5-low','google/gemini-3.5-flash-lite','openai/gpt-6-luna-low'];
    const digitPanel = core;
    const extended = [...core,'anthropic/claude-sonnet-5-5-medium','openai/gpt-6.1-terra-low'].sort();
    const frontier = ['anthropic/claude-opus-5-5-medium','google/gemini-4-carbon-medium','openai/gpt-6.3-astra-medium'];
    assert.deepEqual((await at('.prices tbody tr.is-pick code').allTextContents()).sort(), core);
    assert.equal(picks.length, 13);
    assert.ok(picks.includes('google/gemini-3.1-flash-lite'));
    assert.ok(picks.every(id => !id.includes('gpt-5') && !id.includes('local/') && (id.endsWith('-flash-lite') || !id.includes('gemini-3'))));
    assert.equal(await at('#panel-cost strong').textContent(), '$5.325');
    await shot('picks');
    for (const [preset,expected] of [['default',core],['extended',extended],['frontier',frontier]]) {
      await at('#selection').selectOption(preset);
      assert.deepEqual((await at('.prices tbody code').allTextContents()).sort(), expected);
    }
    await at('#cost-reset').click();
    const fields = ['#input-size','#output-size','#volume','#selection'];
    const values = () => Promise.all(fields.map(selector => at(selector).inputValue()));
    const defaults = await values();
    await at('#input-size').fill('10000');
    await at('#output-size').fill('1000');
    await at('#volume').fill('1000');
    await at('#selection').selectOption('hosted');
    const cost = await at('.prices tbody tr').filter({hasText:'openai/gpt-5.5-low'}).locator('td').last().innerText();
    assert.equal(cost.trim(), '$80.00');
    await fit('calculator');
    await shot('prices');
    await at('#cost-reset').click();
    assert.deepEqual(await values(), defaults);
    assert.equal(await at('#panel-cost strong').textContent(), '$5.325');
    await go('/web/?demo=genai#about-knobs');
    await at('#about-parameters[open] #about-knobs').waitFor();
    await fit('parameters');
    await go('/web/?demo=genai#about-gate');
    await at('#about-gate[open]').waitFor();
    await fit('gate reference');
    await go('/web/?demo=genai#about-rules');
    await at('[data-stove="4"]').click();
    assert.match(await at('[data-stove-col="3"]').textContent(), /cold/);
    await fit('stove comparison');
    // One digit, read with the graph and with the tree. Each side leads to its drawing, and a line there leads back.
    await at('a[href="#about-graph-tree"]:visible').first().click();
    await page.waitForURL(/#about-graph-tree$/);
    assert.equal(await at('.gt-sheet .gt-labeled i').count(), 27);
    assert.deepEqual(await at('.gt-said').evaluateAll(all => all.map(one => one.lastChild.textContent)), ['2', 'yes', 'yes']);
    assert.deepEqual(await at('.gt-end b').allTextContents(), ['8', '8']);
    assert.ok(await at('.gt').evaluate(pair => pair.children[0].getBoundingClientRect().right <= pair.children[1].getBoundingClientRect().left), 'Side by side, on a phone too');
    assert.equal(await at('.gt-play:visible').count(), 0, 'Nothing moves here, so nothing can play again');
    // The list of experiments above can come in later, and not every browser holds the page still then.
    const [stood, stands] = await at('#about-graph-tree').evaluate(async part => {
      const top = () => Math.round(part.getBoundingClientRect().top);
      const drawn = () => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
      const late = document.createElement('div'), before = top();
      late.style.height = '700px';
      document.body.style.overflowAnchor = 'none';
      await drawn();
      document.querySelector('#aboutContent').prepend(late);
      await drawn();
      const after = top();
      late.remove();
      await drawn();
      document.body.style.overflowAnchor = '';
      return [before, after];
    });
    assert.equal(stands, stood, 'The part in the address keeps its place when something comes in above it');
    await fit('graph or tree');
    await shot('graph-or-tree');
    assert.equal(await at('.gt-words > div').isVisible(), false);
    await at('.gt-words summary').click();
    assert.match(await at('.gt-words > div').innerText(), /At the top of the lower loop, trace both strokes away from the junction\./);
    await fit('the exact words');
    await shot('graph-or-tree-exact-words');
    for (const [hash, words] of [['#lab', /^A cheat sheet\./], ['#policy-tree', /^20 questions\./]]) {
      await at('.gt-open[href="?demo=mnist' + hash + '"]').click();
      await at('body.view-lab[data-rush-demo="mnist"] #labWay:visible').waitFor();
      assert.match(await at('#labWay').innerText(), words);
      await fit('line beside the tabs');
      if (hash === '#lab') {
        // Under the graph of labeled digits, a link picks out one that was once misread. The July graph has none.
        await page.waitForFunction(() => document.querySelector('#policyGraphNote')?.textContent.trim());
        if (await at('#policyGraphNote .grow-example').count()) {
          await at('#policyGraphNote .grow-example').click();
          assert.match(await at('.web-digit:visible').innerText(), /This is an 8\s+The model once read it as 2, .*\(dashed line\)\. Now it gets this picture, labeled 8, with every new digit\./);
          assert.match(await page.evaluate(() => window.rushPolicyGraph.focus), /^digit:/);
          await fit('a chosen digit');
          await shot('chosen-digit');
        }
      }
      await at('#labDetails').click();
      assert.equal(await at('#labWay').isVisible(), false, 'Details has no such line');
      await page.goBack();
      await at('body.view-about[data-rush-demo="genai"]').waitFor();
    }
    await view('loop');
    await spendOff();
    // Schedules arrive with area statistics. The field starts hidden on every server.
    await at('#experimentStudyBatch[data-loaded="true"]').waitFor({state:'attached'});
    if (!(await at('#studySchedule').isHidden())) {
      if (await at('#experimentStudyBatch option[value="16"]').isEnabled()) {
        assert.equal(await at('#experimentStudyBatch').inputValue(), '16');
        assert.match(await at('#studyScheduleHint').innerText(), /first answer it on 200 validation images/);
        assert.match(await at('#studyJudgeOutput').innerText(), /confidence.*25 tokens/);
        assert.match(await at('#studyRecheckSummary').innerText(), /original groups/);
        await fit('cold launch settings');
        await shot('cold-settings');
      }
      await at('#experimentStudyBatch').selectOption('custom');
    }
    const selected = await checks(false);
    assert.deepEqual(selected,core);
    assert.equal(await at('#judgePromptVersion').inputValue(),'kg-brief-v1');
    assert.ok(await at('#judgePromptVersion').isDisabled());
    assert.match(await at('#panelAdvice').textContent(), /Gemini 3\.5 Flash-Lite/);
    assert.ok(await at('#experimentLabelCache').isDisabled());
    assert.match(await at('#judgePromptHint').textContent(), /confidence.*25 tokens/);
    assert.equal(await at('#experimentDrafterModel').inputValue(),'openai/gpt-6.3-astra-medium');
    assert.equal(await at('#experimentGateModel').inputValue(),'metric_only');
    assert.equal(await at('#panelEstimate').textContent(),'3 selected · $4.95 per 1,000 items');
    assert.equal(await at('#resetPanel small').textContent(),'3 judges');
    assert.equal(await at('#judgeFilter').inputValue(), 'selected');
    assert.deepEqual(await checks(true), selected, 'Selected-only filter should hide unchecked judges');
    await shot('run');
    await changeTheme('dark');
    await shot('run-dark');
    await changeTheme('light');
    await at('#editJudges').click();
    assert.ok((await checks(true)).length > selected.length);
    for (const group of ['google','anthropic','openai']) {
      await at('#judgeFilter').selectOption(group);
      const visible = await checks(true);
      assert.ok(visible.length && visible.every(id => id.startsWith(group + '/')), group);
      assert.deepEqual(await checks(false), selected, 'Filters should preserve checkboxes');
      await fit('filter ' + group);
    }
    await at('#judgeFilter').selectOption('selected');
    await at('#frontierPanel').click();
    assert.deepEqual(await checks(false),frontier);
    assert.ok(await at('#judgePromptVersion').isDisabled());
    assert.equal(await at('#judgePromptVersion').inputValue(), 'kg-brief-v1');
    await fit('frontier');
    await spendOff();
    await shot('frontier');
    await at('#hostedPanel').click();
    const hosted = await checks(false);
    assert.deepEqual(hosted, extended);
    assert.ok(hosted.every(id => !id.startsWith('local/')));
    await spendOff();
    await fit('hosted');
    await shot('hosted');
    await at('#draftSettings summary').first().click();
    // Text examples and attached images use separate limits.
    assert.equal(await at('#experimentEditMode').inputValue(), 'one');
    assert.equal(await at('#experimentDrafterImages').inputValue(), 'all');
    assert.equal(await at('#experimentStrategy').inputValue(), 'majority_first');
    assert.ok(await at('#drafterImageChoice').isVisible());
    assert.ok(!await at('#draftFileLimit').isVisible());
    for (const id of ['experimentEditMode','experimentDrafterImages','experimentGateObjective','experimentGateModel']) {
      assert.ok(await at('#'+id).isDisabled(),id+' is fixed for simple starts');
    }
    assert.equal(await at('#experimentMaxAnchors').inputValue(),'10');
    assert.equal(await at('#experimentMaxAlignedAnchors').inputValue(),'5');
    assert.equal(await at('#experimentDrafterModel option[value^="google/"]').count(),0);
    await at('#experimentDrafterModel').selectOption('anthropic/claude-fable-5-2-high');
    assert.ok(await at('#fableNote').isVisible());
    await at('#experimentDrafterModel').selectOption('openai/gpt-6.2-sol-medium');
    assert.ok(!await at('#fableNote').isVisible());
    assert.ok(!await at('#experimentDrafterContext option[value="text_and_images"]').evaluate(option => option.disabled));
    // Leaving the text-only drafter gives back the choice made before it.
    assert.equal(await at('#experimentDrafterContext').inputValue(), 'text_and_images');
    await fit('drafter');
    await spendOff();
    assert.deepEqual(await checks(false), hosted);
    console.log(width, cost, 'reset, parameters, filters and text restriction passed. Hosted preset', hosted);
    await at('#resetPanel').click();
    assert.deepEqual(await checks(false), selected);
    assert.equal(await at('#panelEstimate').textContent(),'3 selected · $4.95 per 1,000 items');
    await spendOff();
    // The lab has three tabs. Everything but the graph and the tree is a part of the third, Details.
    const part = async mode => {
      const drawing = ['graph', 'tree'].includes(mode);
      if (!drawing) await at('#labDetails').click();
      await at((drawing ? '#policyMode' : '#labParts') + ' [data-policy-mode="' + mode + '"]').click();
    };
    // Prompt lab: the policy graph controls, the decision tree, the version history and the
    // compiled policy text. They only read, and never start a run.
    assert.equal(await at('#policyEvolution').isVisible(), false, 'The Run page links to the lab instead of holding the policy');
    assert.ok(await at('#experiment .lab-teaser').isVisible());
    await view('lab');
    assert.equal(await at('#run-judges').isVisible(), false);
    await at('#labExperiment p:not([role="status"])').waitFor();
    const [labWords, historyWords] = await page.evaluate(() => {
      const history = document.getElementById('runTimeline').innerText;
      return [document.body.innerText.replace(history, ''), history];
    });
    assert.doesNotMatch(labWords, /\bv\d+\.\d+|July|side test/i, 'The lab opens on the current experiments, without version numbers');
    // The step by step view names its run by its day, and never by a version number.
    assert.doesNotMatch(historyWords, /\bv\d+\.\d+/, 'No version number in the step by step view');
    if (await at('#labNothing').isVisible()) {
      assert.match(await at('#labNothing blockquote').innerText(), /^Is this image AI-generated/, 'The exact question stands where nothing was learned');
    }
    for (const mode of ['tree', 'history', 'prompt', 'graph']) {
      await part(mode);
      await page.waitForTimeout(200);
      await fit('current lab ' + mode);
    }
    await shot('lab-current');
    await go('/web/?demo=mnist#lab');
    await at('#labExperiment p:not([role="status"])').waitFor();
    if (await at('#labNothing').isVisible()) assert.match(await at('#labNothing blockquote').innerText(), /digit in the image/);
    await fit('current lab, digits');
    await go('/web/?demo=genai#about');
    for (const name of ['findings','summary','adjudicate','loop']) {
      await view(name);
      assert.doesNotMatch(await at('main').innerText(), /\bv\d+\.\d+/, 'No version numbers on ' + name);
      await shot(name + '-current');
    }
    // The archive keeps everything from before December 22 with its own pickers.
    await go('/web/?archive=1&demo=genai#lab');
    await at('#policyGraphSvg g.policy-node').first().waitFor();
    assert.ok(await at('#archiveNote').isVisible(), 'Every archived page says so');
    await fit('archived lab');
    assert.equal(await at('#coldGraph').isVisible(),false);
    assert.ok((await at('#policyGraphVersion').boundingBox()).width >= 104);
    await shot('lab');
    // On the page the graph has one bar: play, a track through its versions and the full screen, which holds the search.
    assert.equal(await at('#policyGraphSearch').isVisible(), false);
    const steps = at('#policyGraphSteps'), end = await steps.inputValue();
    await steps.focus();
    await page.keyboard.press('Home');
    await page.waitForFunction(() => document.querySelector('#policyGraphVersion').selectedIndex >= 0 && document.querySelector('#policyGraphSteps').value === '0');
    await page.keyboard.press('End');
    await page.waitForFunction(value => document.querySelector('#policyGraphSteps').value === value, end);
    await at('#policyGraphFull').click();
    await at('.policy-graph-block.is-expanded').waitFor();
    await at('#policyGraphSearch').fill('root');
    assert.match(await at('#policyGraphSearchCount').textContent(), /guidelines? match/);
    await at('#policyGraphSearch').fill('');
    await fit('graph full window');
    await page.keyboard.press('Escape');
    await at('.policy-graph-block.is-expanded').waitFor({state:'detached'});
    // The graph has one more view. Records lists every guideline with its metadata. A traced path
    // shows in both. The address of the retired Explore view opens the graph.
    const guidelines = await at('#policyGraphSvg g.policy-node').count();
    assert.equal(await at('.pgx-modes [data-graph-mode]').count(), 2, 'The graph has two views, Graph and Records');
    assert.equal(await at('.policy-graph-copy .pgx-modes').count(), 1, 'The view switch sits in the header of the graph card');
    await page.evaluate(() => { location.hash = '#lab-explore'; });
    await page.waitForTimeout(250);
    assert.ok(await at('#policyGraphSvg').isVisible(), 'The old Explore address opens the graph');
    assert.equal(await at('.pgx-modes [data-graph-mode="map"]').getAttribute('aria-pressed'), 'true');
    // With the graph, the strip of how it grew shows one card per closed cycle, with the final policy links.
    const growthCards = await at('#experimentKgCycles .kgg-card').count();
    if (growthCards) assert.ok(await at('#experimentKgCycles .kgg-card').first().isVisible(), 'The graph shows how it grew without a click');
    const finalLinks = await at('#experimentKgCycles .experiment-kg-artifact a').count();
    if (finalLinks) assert.ok(await at('#experimentKgCycles .experiment-kg-artifact a').first().isVisible(), 'The final policy links show with the graph');
    await part('rules');
    assert.equal(await at('.pgx-table tbody tr').count(), guidelines, 'Records has one row for each guideline');
    await at('.pgx-table [data-sort="links"]').click();
    await at('.pgx-table th.pgx-col-links[aria-sort]').waitFor();
    await at('.pgx-table .pgx-row-open').first().click();
    await at('#policyNodeRecord .pgx-facts').waitFor();
    assert.ok(await at('#policyNodeRecord details.pgx-fold').count() >= 2, 'The record lists its links and its history');
    await at('#policyNodeRecord details[data-fold="history"] summary').click();
    await at('#policyNodeRecord .pgx-spark-bar, #policyNodeRecord details[data-fold="history"] .pgx-quiet').first().waitFor();
    const far = await at('#pgxPathTo option').evaluateAll(options => options.map(option => option.value).filter(Boolean).pop());
    await at('#pgxPathTo').selectOption(far);
    await at('.pgx-path:not([hidden])').waitFor();
    await fit('graph records');
    await shot('records');
    await part('graph');
    assert.ok(await at('#policyGraphSvg').isVisible());
    assert.ok(await at('#policyGraphSvg g.policy-node.on-path').count() >= 2, 'The traced path shows on the map');
    await at('#pgxPathClear').click();
    await at('.pgx-path').waitFor({state:'hidden'});
    assert.equal(await at('#policyGraphSvg .on-path').count(), 0);
    await part('tree');
    await at('#policy-tree:not([hidden]) #tvSvg g.tv-node').first().waitFor();
    assert.equal(await at('.policy-graph-block').isVisible(), false);
    assert.equal(await at('#treeStudy').isVisible(), false);
    assert.match(await at('#tvVersions').innerText(), /^(Step \d+ of \d+\.|The tree that was kept:)/, 'One line says what the tree on show learned');
    assert.ok((await at('#tvSvg').boundingBox()).y < height * 0.75, 'Tree is visible at entry');
    await fit('decision tree');
    await shot('tree');
    // A branch folds into its question and opens again.
    const treeNodes = await at('#tvSvg g.tv-node').count();
    if (await at('#tvSvg g.tv-node.kind-question').count()) {
      await at('#tvSvg g.tv-node.kind-question').first().dispatchEvent('click');
      await at('#tvPanel [data-tv-action="fold"]').click();
      await at('#tvSvg g.tv-node.is-folded .tv-fold').waitFor();
      assert.ok(await at('#tvSvg g.tv-node:not(.is-leaving)').count() < treeNodes, 'Folding hides the branch');
      await fit('decision tree folded');
      await at('#tvPan [data-tv-action="unfold"]').click();
      await page.waitForFunction(n => document.querySelectorAll('#tvSvg g.tv-node:not(.is-leaving)').length === n, treeNodes);
    }
    // The learning sandbox refits its tree in the page when a training label changes. Nothing is sent.
    await part('sandbox');
    await at('#lab-sandbox:not([hidden]) #labDiagram .lab-node').first().waitFor();
    await at('#policy-tree').waitFor({state:'hidden'});
    assert.equal(await at('.policy-graph-block').isVisible(), false);
    assert.equal(await page.evaluate(() => location.hash), '#lab-sandbox');
    assert.ok(await at('#lab-sandbox .lab-sandbox-banner').isVisible(), 'The sandbox says its examples are synthetic');
    await at('#lab-sandbox .lab-training > summary').click();
    assert.ok(await at('#labRestore').isDisabled(), 'Nothing to restore before an edit');
    const fitted = await at('#labDiagram').innerText();
    const labelCount = at('[data-lab-count="2"]');
    const most = await labelCount.locator('option').last().getAttribute('value');
    await labelCount.selectOption(most === await labelCount.inputValue() ? '0' : most);
    await page.waitForFunction(before => document.querySelector('#labDiagram').innerText !== before, fitted);
    assert.match(await at('#labComparison').innerText(), /[1-4] of 4 answer pairs changed/);
    await at('#labComparison button').first().click();
    await at('#labResult').waitFor();
    await fit('learning sandbox');
    await shot('sandbox');
    await at('#labRestore').click();
    await page.waitForFunction(before => document.querySelector('#labDiagram').innerText === before, fitted);
    assert.match(await at('#labComparison').innerText(), /0 of 4 answer pairs changed/);
    await part('history');
    await at('#ttUnlock').waitFor();
    await at('#lab-history').waitFor();
    await at('#lab-sandbox').waitFor({state:'hidden'});
    assert.equal(await at('.policy-graph-block').isVisible(), false);
    assert.equal(await at('#labParts [data-policy-mode="history"]').textContent(), 'Traces');
    // Audit: one lane column per closed cycle replaces the cycle timeline. A column picks the cycle
    // for the whole lab, and the case file below shows its trail. Nothing here is sent anywhere.
    const chips = await at('#experimentKgCycles .experiment-kg-chip').count();
    if (chips) {
      assert.equal(await at('#experimentKgCycles .hx-stepper').isVisible(), false, 'The audit lanes replace the cycle timeline');
      const cols = at('#labAudit .audit-col');
      assert.equal(await cols.count(), chips, 'One lane column per closed cycle');
      await cols.first().click();
      await at('#labAudit .audit-col[aria-pressed="true"]').first().waitFor();
      assert.equal(await cols.first().getAttribute('aria-pressed'), 'true');
      await cols.last().click();
      await page.waitForFunction(() => document.querySelector('#labAudit .audit-col:last-child')?.getAttribute('aria-pressed') === 'true');
      // A run that only read the starting policy has one column.
      if (chips > 1) {
        await page.keyboard.press('ArrowLeft');
        await page.waitForFunction(n => document.querySelectorAll('#labAudit .audit-col')[n - 2]?.getAttribute('aria-pressed') === 'true', chips);
      }
      assert.ok(await at('#labAudit .audit-case .audit-step').count() >= 1, 'The case file shows the trail of the picked cycle');
      assert.ok(await at('#labAudit .audit-chart .audit-pt').count() >= 1, 'The growth chart has a point per cycle');
      const sorter = at('#labAudit [data-audit-anchors] [data-sort-images]').first();
      if (await sorter.count()) {
        const scores = () => at('#labAudit [data-audit-anchors] [data-difficulty]').evaluateAll(cards =>
          cards.filter(c=>c.dataset.difficulty!=='').map(c=>Number(c.dataset.difficulty)));
        await sorter.selectOption('difficulty');
        const sorted = await scores();
        assert.deepEqual(sorted,[...sorted].sort((a,b)=>b-a));
        await sorter.selectOption('id');
      }
      await fit('audit trail');
      await shot('audit');
      // From the graph, "Trace this change" opens the trail of the cycle that made the shown version.
      await part('graph');
      await at('#policyGraphSvg').waitFor();
      if (await at('#policyGraphNote .grow-trace').count()) {
        const k = await at('#policyGraphNote .grow-trace').getAttribute('data-trace');
        await at('#policyGraphNote .grow-trace').click();
        await at('#lab-history').waitFor();
        await page.waitForFunction(want => document.querySelector('#labAudit .audit-col[aria-pressed="true"]')?.dataset.auditK === want, k);
      } else {
        await part('history');
      }
    }
    await fit('version history');
    await part('drafter');
    await at('#lab-drafter[data-ready="true"]').waitFor();
    assert.equal(await at('#draftStudy').inputValue(), '21');
    assert.equal(await at('#draftSteps button').count(), 5);
    await at('#draftStudy').selectOption('20');
    assert.equal(await at('#draftStudy').inputValue(), '20');
    assert.equal(await at('#draftSteps button').count(), 2);
    assert.equal(await at('#draftMemory').count(), 0);
    await at('#draftStudy').selectOption('19');
    assert.equal(await at('#draftSteps button').count(), 5);
    assert.equal(await at('#draftStudy').inputValue(), '19');
    await at('#draftMemory[data-ready=true]').waitFor();
    await at('#draftMemoryStep').selectOption('3');
    assert.ok((await at('.draft-memory-instructions code').first().textContent()).length > 100);
    assert.match(await at('#draftCold code').textContent(), /confident mistakes/);
    await fit('cold start and feedback');
    await at('#draftStudy').selectOption('18');
    assert.equal(await at('#draftSteps button').count(), 4);
    await at('#draftStudy').selectOption('17');
    assert.equal(await at('#draftSteps button').count(), 2);
    await at('#draftStudy').selectOption('16');
    assert.equal(await at('#draftStudy').inputValue(), '16');
    assert.match(await at('#draftRecord').textContent(), /Waxy skin/);
    assert.match(await at('#draftRecord').textContent(), /76% → 74%/);
    await fit('drafter');
    await page.waitForTimeout(350);
    await shot('drafter');
    await at('#draftSteps [data-iteration="3"]').click();
    assert.match(await at('#draftRecord').textContent(), /Rigid edges and grids/);
    await at('#draftStudy').selectOption('14');
    await at('#draftOriginal summary').click();
    assert.ok((await at('#draftOriginal code').textContent()).length > 1000);
    await fit('drafter original instructions');
    await part('prompt');
    await at('#judgeAudit[data-ready="true"]').waitFor();
    const judge = at('#judgeAudit');
    assert.match(await at('#judgeCurrent').innerText(), /Is this image AI-generated/);
    assert.match(await at('#judgeCurrent').innerText(), /195 of 200/);
    await at('#judgeEarlier > summary').click();
    assert.match(await judge.innerText(), /173 \/ 200 right/);
    await at('#judgeRows [data-choice="apply"]').click();
    assert.match(await judge.innerText(), /174 \/ 200 right/);
    await page.waitForTimeout(350);
    await judge.evaluate(n => window.scrollBy(0, n.getBoundingClientRect().top - 70));
    await page.waitForTimeout(350);
    await fit('new judge prompt');
    await shot('judge');
    await at('#judgePanel summary').click();
    assert.match(await at('#judgePanel').innerText(), /94% recall · 1% FPR/);
    assert.match(await at('#judgePanel').innerText(), /91% recall · 3% FPR/);
    await at('#judgePanel summary').click();
    await at('#judgeRows [data-choice="standard"]').click();
    assert.match(await at('#judgeDetail').innerText(), /50 were assigned/);
    await at('#judgeDetail summary').first().click();
    assert.match(await at('#judgeDetail code').textContent(), /outside priors/);
    await fit('full judge prompt');
    await at('#judgeVariant').selectOption('cold');
    assert.match(await judge.innerText(), /141 \/ 200 right/);
    await at('#judgeReader').selectOption('gemini_');
    assert.match(await judge.innerText(), /169 \/ 200 right/);
    await at('#judgeReader').selectOption('haiku_');
    assert.match(await judge.innerText(), /196 \/ 200 right/);
    await at('#labPromptText, #labPromptEmpty').first().waitFor();
    if (await at('#labPromptText').isVisible()) {
      const first = await at('#labPromptText code').textContent();
      assert.ok(first.length > 200, 'The compiled policy has text');
      // A version grown from the simple question offers the prompt and its files, an older one its compressed form.
      await at('#labPromptRender [data-render][aria-pressed="false"]').first().click();
      await page.waitForFunction(before => document.querySelector('#labPromptText code').textContent !== before, first);
    }
    assert.ok(await at('#provenance').isVisible());
    await fit('judge prompt');
    await shot('prompt');
    await part('graph');
    await at('#lab-prompt').waitFor({state:'hidden'});
    assert.ok(await at('.policy-graph-block').isVisible());
    assert.equal(await at('#provenance').isVisible(), false);
    console.log(width, 'prompt lab passed: graph search, full window, records, path, decision tree with a folded branch, learning sandbox refit, version history and compiled policy');
    for (const name of ['summary','adjudicate','benchmarks']) {
      await go('/web/?archive=1&demo=genai#' + name);
      await at('body.view-' + name + ' section[data-view="' + name + '"]').waitFor();
      await at({summary:'#summaryTable > *', adjudicate:'#adjudicateSummary > *', benchmarks:'#benchmarksTable > *'}[name]).first().waitFor();
      await fit('archived ' + name);
      await shot(name);
    }
    await checkTheme('light');
    const checkDirectNames = async () => {
      const names = [
        'Gemini Decision 2 · Decisions API', 'GPT-6 Luna · Decisions API',
        'Gemini 3.1 Flash-Lite · standard API', 'GPT-6 Luna · standard API (low)'
      ];
      assert.deepEqual(await at('.fx-direct li > span:first-child').allTextContents(), names);
      assert.deepEqual(await at('.fx-direct details p b').allTextContents(), names);
      assert.deepEqual((await at('.fx-models tbody th').allTextContents()).slice(0, 4), names);
    };
    await go('/web/?demo=genai#rule-study');
    await at('#rule-study .rs-chart').waitFor();
    await at('#repeatability .rp-writer').waitFor();
    await at('#apo-run').waitFor();
    await fit('direct rule study link after the other reports load');
    const position = await at('.fx-direct + #rule-study').boundingBox();
    assert.ok(position && position.y >= 0 && position.y < height / 2, 'direct link still on screen');
    await go('/web/?demo=genai#focused-batches');
    const fb = at('#focused-batches');
    await fb.locator('.fb-chart').first().waitFor();
    await page.waitForTimeout(450);
    await fit('mixed and focused comparison');
    const fbBox = await fb.boundingBox();
    assert.ok(fbBox && fbBox.y >= 0 && fbBox.y < height / 2, 'direct link for the batch comparison');
    assert.equal(await fb.locator('.fb-chart').count(), 2);
    assert.equal(await fb.locator('.fb-pick').count(), 5);
    assert.equal(await fb.locator('.fb-ledger').count(), 2);
    assert.doesNotMatch(await fb.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    assert.match(await fb.locator('a[download]').first().getAttribute('href'), /focused-batches\.json/);
    await shot('focused');
    await fb.locator('.fb-pick[data-step="1"]').click();
    const stepOne = await fb.locator('.fb-detail').textContent();
    await fb.locator('.fb-pick[data-step="5"]').click();
    assert.notEqual(await fb.locator('.fb-detail').textContent(), stepOne);
    await fb.locator('.fb-chart').first().evaluate(el => el.scrollIntoView({block:'center'}));
    await page.waitForTimeout(350);
    await shot('focused-charts');
    await fit('focused charts and final step');
    await go('/web/?demo=genai#kg-growth');
    const growth = at('#kg-growth');
    await growth.locator('.growth-chart').first().waitFor();
    await page.waitForTimeout(450);
    await fit('GenAI growth chart');
    const growthBox = await growth.boundingBox();
    assert.ok(growthBox && growthBox.y >= 0 && growthBox.y < height / 2, 'direct link for the five steps');
    assert.equal(await growth.locator('.growth-chart').count(), 2);
    assert.equal(await growth.locator('.growth-pick').count(), 5);
    assert.doesNotMatch(await growth.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    assert.match(await growth.locator('a[download]').first().getAttribute('href'), /kg-growth\.json/);
    await shot('growth');
    for (const mode of ['growth', 'replay']) {
      if (mode === 'replay' && !await growth.locator('.replay-chart').count()) continue;
      const pick = i => growth.locator('.' + mode + '-pick[data-step="' + i + '"]');
      const detail = growth.locator('.' + mode + '-detail');
      await pick(1).click();
      const first = await detail.textContent();
      await pick(5).click();
      assert.notEqual(await detail.textContent(), first);
      if (mode === 'replay') {
        assert.match(await detail.locator('.growth-branch').textContent(), /Surface texture/);
        assert.match(await detail.textContent(), /Fused portrait edges/);
        await detail.evaluate(el => el.scrollIntoView({block:'center'}));
        await page.waitForTimeout(350);
        await shot('replay-node');
      }
      await growth.locator('.' + mode + '-chart').first().evaluate(el => el.scrollIntoView({block:'center'}));
      await page.waitForTimeout(350);
      await shot(mode + '-rates');
      await fit(mode + ' plots and details');
    }
    await go('/web/?archive=1&demo=genai#archive');
    await at('#studyResults[data-ready=true]').waitFor();
    await at('#studyNotes > summary').click();
    await at('#coldGraph[data-ready="true"]').waitFor();
    assert.equal(await at('#cgRun').inputValue(), '0');
    assert.match(await at('#coldGraph .cg-root').textContent(), /Is this image AI-generated/);
    assert.match(await at('#cgRun option:checked').textContent(), /Run 21/);
    assert.ok(await at('#coldGraph [data-node]').count() >= 2);
    await at('#cgRun').selectOption('1');
    assert.equal(await at('#coldGraph [data-node]').count(), 3);
    await at('#coldGraph [data-node="0"]').click();
    assert.match(await at('#cgDetail').textContent(), /Step 1, draft 1/);
    await at('#cgRun').selectOption('2');
    assert.equal(await at('#coldGraph [data-node]').count(), 9);
    await at('#cgRun').selectOption('0');
    await fit('Cold-start graph');
    await at('#treeStudy[data-ready=true]').waitFor();
    await at('#treeStudy [data-ts-node="r"]').click();
    assert.match(await at('#tsDetail').textContent(), /texture/i);
    await at('#treeStudy [data-ts-step="2"]').click();
    assert.match(await at('#tsTrial').textContent(), /82 fixed/);
    await at('#treeStudy [data-ts-run="1"]').click();
    assert.match(await at('#tsReport').textContent(), /177/);
    await at('#treeStudy [data-ts-run="0"]').click();
    await at('#briefStudy[data-ready=true]').waitFor();
    assert.match(await at('#coldVersions').innerText(), /84.5%/);
    assert.match(await at('#coldVersions').innerText(), /19.5%/);
    assert.match(await at('#coldVersions').innerText(), /0.0566/);
    assert.match(await at('#coldProjection').innerText(), /198 false alarms/);
    await at('#briefStudy').evaluate(n => window.scrollBy(0, n.getBoundingClientRect().top - 70));
    await page.waitForTimeout(350);
    await shot('cold');
    await at('#coldSteps [data-step="2"]').click();
    assert.match(await at('#coldDetail').innerText(), /16\/16/);
    await at('#coldJudge').selectOption('openai/gpt-6-luna-low');
    await at('#coldShare').selectOption('5');
    assert.doesNotMatch(await at('#briefStudy').innerText(), /undefined|NaN/);
    await fit('cold comparisons');
    await at('#studyNotes > summary').click();
    if (!(await at('#historicalFindings').evaluate(e=>e.open))) await at('#historicalFindings > summary').click();
    await at('#findings-versus').waitFor();
    assert.match(await at('#findings-title').textContent(), /GenAI/);
    assert.deepEqual((await at('.fx-direct li b').allTextContents()).map(Number), [172, 174, 162, 167]);
    await at('.fx-direct summary').click();
    await checkDirectNames();
    await fit('GenAI four direct baselines');
    await at('#apo-run').waitFor();
    const card = at('#apo-comparison');
    await card.screenshot({ path: prefix + '-' + width + '-apo.png', animations: 'disabled' });
    const options = await at('#apo-run option').allTextContents();
    assert.ok(options.some(label => label.startsWith('Run 6 ')));
    for (let index = 0; index < options.length; ++index) {
      await at('#apo-run').selectOption({index});
      await at('.apo-evidence > summary').click();
      assert.equal(await at('.apo-rates tbody tr').count(), 2);
      assert.doesNotMatch(await card.textContent(), /undefined|NaN|\[object Object\]/);
      if (options[index].startsWith('Run 6 ')) {
        assert.equal(await at('.apo-evidence li').count(), 6);
        assert.match(await card.textContent(), /4 corrected, 7 newly wrong/);
        assert.match(await card.textContent(), /5 corrected, 5 newly wrong/);
      }
      await fit('GenAI KG history ' + index);
    }
    const rules = at('#rule-study');
    await rules.locator('.rs-chart').waitFor();
    const order = rules.locator('polyline.rs-order');
    assert.equal(await order.evaluate(el => el.points.length), 7);
    assert.notEqual(await order.evaluate(el => getComputedStyle(el).strokeDasharray), 'none');
    assert.equal(await rules.locator('.rs-arm').count(), 3);
    assert.equal(await rules.locator('.rs-pick').count(), 6);
    assert.equal(await rules.locator('.rs-scaled').count(), 1);
    const details = rules.locator('.rs-detail');
    await rules.locator('.rs-pick[data-proposal="1"]').click();
    const firstRule = await details.textContent();
    await rules.locator('.rs-pick[data-proposal="6"]').click();
    assert.notEqual(await details.textContent(), firstRule);
    assert.doesNotMatch(await rules.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    assert.match(await rules.locator('a[download]').first().getAttribute('href'), /rule-study\.json/);
    await rules.evaluate(node => node.scrollIntoView({block:'start'}));
    await page.waitForTimeout(450);
    await page.screenshot({path:prefix+'-'+width+'-rules.png'});
    await rules.locator('.rs-chart').evaluate(node => node.scrollIntoView({block:'center'}));
    await page.waitForTimeout(450);
    await page.screenshot({path:prefix+'-'+width+'-rule-plot.png'});
    await fit('GenAI single rule chart and comparisons');
    const study = at('#anchor-study');
    await study.locator('.as-lead').waitFor();
    assert.equal(await study.locator('.as-arm').count(), 3);
    assert.equal(await study.locator('.as-step').count(), 6);
    assert.ok(await study.locator('.as-records li').count() >= 2);
    assert.doesNotMatch(await study.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    await study.evaluate(node => node.scrollIntoView({block:'start'}));
    await page.waitForTimeout(400);
    await page.screenshot({path:prefix+'-'+width+'-anchor.png'});
    for (const summary of await study.locator('summary').all()) await summary.click();
    await fit('GenAI visual drafting controls and rejection audit');
    const rp = at('#repeatability');
    await rp.locator('.rp-writer').waitFor();
    assert.equal(await rp.locator('.rp-step').count(), 2);
    assert.equal(await rp.locator('.rp-writer .rp-pair').count(), 6);
    assert.equal(await rp.locator('.rp-records li').count(), 18);
    assert.doesNotMatch(await rp.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    for (const [selector, label] of [['.rp-checks', 'repeat'], ['.rp-writer', 'drafter']]) {
      await rp.locator(selector).evaluate(node => node.scrollIntoView({block:'start'}));
      await page.waitForTimeout(400);
      await page.screenshot({path:prefix+'-'+width+'-'+label+'.png'});
    }
    for (const summary of await rp.locator('summary').all()) await summary.click();
    await fit('GenAI rechecks, draft pairs and costs');
    const kg = at('#kg-schedules');
    await kg.locator('.kg-reliability').waitFor();
    assert.equal(await kg.locator('.kg-run').count(), 2);
    assert.equal(await kg.locator('.kg-step').count(), 6);
    assert.match(await kg.innerText(), /0 missing votes out of 200/);
    assert.doesNotMatch(await kg.textContent(), /undefined|NaN|dev_golden_|sample_id/);
    await kg.evaluate(node => node.scrollIntoView({block:'start'}));
    await page.waitForTimeout(400);
    await page.screenshot({path:prefix+'-'+width+'-kg-schedules.png'});
    for (const summary of await kg.locator('summary').all()) await summary.click();
    await fit('GenAI learning, judges, proposals and audit');
    assert.equal(await kg.locator('.kg-step[open]').count(), 6);
    await kg.locator('.kg-step').first().evaluate(node => node.scrollIntoView({block:'center'}));
    await page.waitForTimeout(400);
    await page.screenshot({path:prefix+'-'+width+'-kg-steps.png'});
    const comparison = at('#image-batching');
    await comparison.locator('select').waitFor();
    for (const value of ['1', '2']) {
      await comparison.locator('select').selectOption(value);
      assert.equal(await comparison.locator('.batch-judge').count(), 4);
      assert.match(await comparison.innerText(), /Majority vote/);
      assert.doesNotMatch(await comparison.innerText(), /undefined|NaN/);
      await fit('image grouping ' + value);
    }
    await comparison.locator('summary').click();
    assert.equal(await comparison.locator('.batch-audit table').count(), 4);
    await fit('image grouping audit');
    await comparison.evaluate(node => node.scrollIntoView({block:'start'}));
    await page.waitForTimeout(400);
    await page.screenshot({path:prefix+'-'+width+'-images-per-call.png'});
    for (const summary of await at('.apo-tree summary').all()) await summary.click();
    assert.match(await card.textContent(), /34 candidate splits/);
    await fit('GenAI tree history');
    await at('.apo-development summary').click();
    assert.equal(await at('.apo-development li').count(), 5);
    assert.match(await at('.apo-development').textContent(), /4 of 5 passed training/);
    assert.match(await at('.apo-development').textContent(), /12 earlier training images/);
    assert.match(await at('.apo-development').textContent(), /protected test/);
    assert.doesNotMatch(await card.textContent(), /undefined|NaN/);
    assert.equal(await at('.apo-individual').count(), 8);
    assert.match(await at('.apo-individual').last().textContent(), /40 → 38 of 50.*7 → 9 of 50/);
    await fit('GenAI development results');
    await at('#decisions-audit .da-runs > summary').click();
    assert.equal(await at('#decisions-audit .da-run').count(), 5);
    assert.match(await at('#da-title').textContent(), /GenAI/);
    await at('#decisions-audit .da-run > summary').first().click();
    assert.match(await at('#decisions-audit .da-run[open]').textContent(), /zs-20261221T070153-1c0ba9/);
    await at('#decisions-audit .da-errors > summary').click();
    assert.equal(await at('#decisions-audit .da-errors tbody tr').count(), 14);
    assert.doesNotMatch(await at('#decisions-audit .da-errors').textContent(), /undefined/);
    assert.deepEqual(await at('#decisions-audit .da-panes thead th:first-child').allTextContents(), ['Decisions API','Standard API']);
    assert.match(await at('#decisions-audit .da-panes').textContent(), /Cutoff tuned/);
    assert.match(await at('#decisions-audit .da-panes').textContent(), /prompts and rules stayed fixed/);
    assert.match(await at('#decisions-audit .da-vote').textContent(), /64 usable votes in 66 calls.*3.7 seconds/);
    await fit('GenAI run audit');
    await at('#decisions-audit .da-runs > summary').click();
    assert.match(await at('.fx-vs').textContent(), /25 more AI images/);
    await at('.fx-method summary').click();
    await fit('GenAI methods');
    await at('.fx-area-switch a').click();
    await at('body[data-rush-demo="mnist"] #studyResults[data-ready=true]').waitFor();
    if (!(await at('#historicalFindings').evaluate(e=>e.open))) await at('#historicalFindings > summary').click();
    await at('body[data-rush-demo="mnist"] #findings-versus').waitFor();
    assert.match(await at('#findings-title').textContent(), /MNIST/);
    assert.deepEqual((await at('.fx-direct li b').allTextContents()).map(Number), [185, 169, 187, 194]);
    await at('.fx-direct summary').click();
    await checkDirectNames();
    await fit('MNIST four direct baselines');
    await at('.apo-evidence > summary').click();
    assert.match(await card.textContent(), /Macro recall/);
    assert.match(await card.textContent(), /Run 13/);
    assert.equal(await at('.apo-tree').count(), 0);
    assert.equal(await at('.apo-development').count(), 0);
    assert.equal(await at('#image-batching').count(), 0);
    assert.equal(await at('#labParts [data-policy-mode="drafter"]').isVisible(), false);
    assert.equal(await at('#focused-batches').count(), 0);
    assert.equal(await at('#kg-growth').count(), 0);
    assert.equal(await at('#rule-study').count(), 0);
    assert.equal(await at('#anchor-study').count(), 0);
    assert.equal(await at('#repeatability').count(), 0);
    assert.equal(await at('#kg-schedules').count(), 0);
    await fit('MNIST KG history');
    await at('#decisions-audit .da-runs > summary').click();
    assert.equal(await at('#decisions-audit .da-run').count(), 3);
    assert.match(await at('#da-title').textContent(), /MNIST/);
    await at('#decisions-audit .da-run > summary').first().click();
    assert.match(await at('#decisions-audit .da-run[open]').textContent(), /zs-20261221T070242-8d5577/);
    assert.equal(await at('#decisions-audit .da-errors').count(), 0);
    await fit('MNIST run audit');
    await at('#decisions-audit .da-runs > summary').click();
    assert.doesNotMatch(await at('.fx-vs').textContent(), /25 more AI images/);
    await at('.fx-method summary').click();
    assert.match(await at('.fx-method').textContent(), /196 of 200/);
    await fit('MNIST methods');
    await shot('mnist-findings');
    await view('loop');
    assert.deepEqual(await checks(false), digitPanel);
    assert.match(await at('#panelAdvice').textContent(), /Gemini 3\.5 Flash-Lite/);
    await at('#experimentStudyBatch[data-loaded="true"]').waitFor({state:'attached'});
    if (await at('#experimentStudyBatch option[value="40"]').isEnabled()) {
      assert.equal(await at('#experimentStudyBatch').inputValue(),'40');
      assert.match(await at('#studyQuestion').innerText(),/digit/);
      assert.match(await at('#studyLoopSummary').innerText(),/5 batches of 40/);
    }
    await spendOff();
    console.log(width, 'views passed, optional history files absent', missing.size);
    assert.deepEqual([...problems], []);
  } catch (error) {
    await shot('error').catch(() => {});
    console.error(width, page.url(), error, [...problems]);
    process.exitCode = 1;
  } finally {
    await ctx.close();
  }
}

(async () => {
  const browser = await chromium.launch({headless: true});
  try {
    // Both screens at once. RUSH_SMOKE_WIDTH=390 or 1440 checks one.
    const only = Number(process.env.RUSH_SMOKE_WIDTH);
    await Promise.all([[390, 844], [1440, 950]].filter(([width]) => !only || only === width)
      .map(([width, height]) => testScreen(browser, width, height)));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
