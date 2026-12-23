// Use the Mac mini's cached Playwright when it exists, otherwise whichever one Node can resolve.
function loadPlaywright() {
  try { return require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright'); }
  catch { return require('playwright'); }
}
const {chromium} = loadPlaywright();
const assert = require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:950},serviceWorkers:'block',reducedMotion:'reduce'});
  const base=process.env.RUSH_BASE_URL||'http://127.0.0.1:8876';
  page.setDefaultTimeout(10000);
  await page.route('**/*',route=>{
    const req=route.request(),url=new URL(req.url());
    if(req.method()!=='GET'||url.pathname==='/api/insights'){
      errors.push(req.method()+' '+url.pathname);
      return route.abort();
    }
    if(url.origin!==base)return route.abort();
    if(url.pathname==='/api/runs') return new Promise(resolve=>setTimeout(resolve,850)).then(()=>route.continue());
    return route.continue();
  });
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const snap=async (label,what)=>{await page.locator(what).first().evaluate(e=>e.scrollIntoView({block:'start'}));await page.waitForTimeout(200);await page.screenshot({path:(process.env.SCREENSHOT_DIR || __dirname)+'/detail-'+label+'.png'})}
  const fit=async(name)=>{
    const dims=await page.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]);
    if(dims[1]>dims[0]+1) errors.push([name,dims]);
  };
  // RUSH_LAYOUT_DEMO=mnist checks the demo whose run records are in the repository.
  await page.goto(base+'/?demo='+(process.env.RUSH_LAYOUT_DEMO||'genai')+'#loop',{waitUntil:'domcontentloaded'});
  // The judge cards show once a custom panel is chosen, or where no fixed schedule can run.
  await page.waitForFunction(()=>document.querySelector('#experimentStudyBatch').dataset.loaded);
  if(await page.locator('#studySchedule').isVisible())await page.locator('#experimentStudyBatch').selectOption('custom');
  await page.click('#hostedPanel');await page.waitForTimeout(1800);
  assert.equal(await page.locator('.model-select-input:checked').count(),5);
  assert.equal(await page.locator('.model-pick--local .model-select-input:checked').count(),0);
  await page.click('#resetPanel');
  assert.deepEqual(await page.locator('.model-select-input:checked').evaluateAll(nodes => nodes.map(n => n.value).sort()),
    ['anthropic/claude-haiku-5-5-low','google/gemini-3.5-flash-lite', 'openai/gpt-6-luna-low']);
  assert.equal(await page.locator('#panelEstimate').textContent(),'3 selected · $4.95 per 1,000 items');
  // The run's progress opens on recall against false positives; one metric over the cycles is the fallback.
  // Runs from before December 22, 2026 are in the archive.
  await page.goto(base+'/?archive=1&demo='+(process.env.RUSH_LAYOUT_DEMO||'genai')+'#run-history',{waitUntil:'domcontentloaded'});
  await page.locator('#previousRunRecords').evaluate(fold => { fold.open = true; });
  await page.waitForFunction(()=>[...document.querySelectorAll('#experimentTrade svg, #experimentChart svg')].some(e=>e.checkVisibility()));
  await snap('history','#run-history');await snap('ledger','#experimentLedger');
  // The policy graph is in the Prompt lab, which shows the Run section's policy block on its own.
  await page.evaluate(()=>{location.hash='lab'});await page.waitForSelector('body.view-lab #policyGraphSvg g.policy-node');
  await snap('graph','#policyEvolution');
  // Light is the default. One click on the switch shows the dark theme, a second one goes back.
  await page.click('#themeToggle');await page.waitForSelector('html[data-theme="dark"]');await snap('graph-dark','#policyEvolution');
  await page.evaluate(()=>{location.hash='run-history'});await page.waitForSelector('body.view-loop');await snap('history-dark','#run-history');
  await page.click('#themeToggle');await page.waitForSelector('html[data-theme="light"]');
  for(const w of [320,360,390,430,768,850,1024,1252,1280,1366]){
    await page.setViewportSize({width:w,height:910});
    for(const view of ['about','loop','lab','findings','summary','adjudicate']){
     // Summary and Review are reached from the row under Results, which opens on Findings.
     if(['summary','adjudicate'].includes(view)) await page.click('#resultsNav [data-view-link="'+view+'"]');
     else await page.locator('#viewSwitcher button[data-view="'+view+'"]').click();
     await page.waitForSelector('body.view-'+view);
     await fit(view);
     if (w===320 && ['about','loop'].includes(view)) await snap('small-'+view,'.hero');
     if(view==='about' && [768,1024].includes(w))await snap('tablet-'+w,'.hero');
     if(w===390 && view==='loop')await snap('small-history','#run-history');
     if(view==='lab'){
      // Each part of the lab must fit the width too.
      for(const part of ['tree','graph']){
       await page.click('#policyMode [data-policy-mode="'+part+'"]');await page.waitForTimeout(350);await fit('lab '+part);
      }
      await page.click('#labDetails');
      for(const part of ['history','rules','drafter','prompt','sandbox','runs']){
       const button=page.locator('#labParts [data-policy-mode="'+part+'"]');
       if(!await button.isVisible())continue;
       await button.click();await page.waitForTimeout(350);await fit('lab '+part);
      }
     }
    }
    // The archive keeps its own pages, which must fit as well.
    if([320,390,768,1280].includes(w)){
    await page.goto(base+'/?archive=1&demo='+(process.env.RUSH_LAYOUT_DEMO||'genai')+'#lab',{waitUntil:'load'});
    await page.waitForSelector('body.view-lab #policyGraphSvg g.policy-node');await fit('archived lab');
    for(const view of ['loop','summary','adjudicate','archive']){
     await page.evaluate(hash=>{location.hash=hash},view);await page.waitForSelector('body.view-'+(view==='archive'?'benchmarks':view));await fit('archived '+view);
    }
    await page.goto(base+'/?demo='+(process.env.RUSH_LAYOUT_DEMO||'genai')+'#about',{waitUntil:'load'});
    }
    console.log('Checked',w);
  }
  await page.setViewportSize({width:1440,height:950});
  for(const view of ['benchmarks','summary','adjudicate']){
   await page.evaluate(hash=>{location.hash=hash},view==='benchmarks'?'archive':view);await page.waitForSelector('body.view-'+view);
   const button=view==='benchmarks'?'#benchmarksTable details summary':'#'+view+'Table .experiment-detail-toggle';
   await page.locator(button).first().click();
   await snap('open-'+view,view==='benchmarks'?'#benchmarksTable':('#'+view+'Table .result-detail'));
   await fit(view+' details');
  }
  assert.deepEqual(errors,[]);
 }finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
