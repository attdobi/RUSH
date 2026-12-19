const {chromium} = require(process.env.HOME + '/.npm/_npx/bbb8a2c4738e2b0c/node_modules/playwright');
const assert = require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1440,height:950},serviceWorkers:'block',reducedMotion:'reduce'});
  const base='http://127.0.0.1:8876';
  page.setDefaultTimeout(10000);
  await page.route('**/*',route=>{
    const req=route.request(),url=new URL(req.url());
    if(req.method()!=='GET'||url.origin!==base)return route.abort();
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
  await page.goto(base+'/?demo=genai#loop',{waitUntil:'domcontentloaded'});
  await page.click('#hostedPanel');await page.waitForTimeout(1800);
  assert.equal(await page.locator('.model-select-input:checked').count(),5);
  assert.equal(await page.locator('.model-pick--local .model-select-input:checked').count(),0);
  await page.click('#resetPanel');
  assert.equal(await page.locator('.model-select-input:checked').count(),3);
  await page.waitForSelector('#experimentChart svg');
  await snap('history','#run-history');await snap('ledger','#experimentLedger');await page.click('.run-jumps [href="#policyEvolution"]');
  await page.waitForSelector('#policyGraphSvg');
  await snap('graph','#policyEvolution');
  await page.click('#themeToggle');await snap('graph-light','#policyEvolution');await page.click('.lab-history a');
  await snap('history-light','#run-history');
  await page.click('#themeToggle');
  for(const w of [320,360,390,430,461,580,768,850,1001,1024,1111,1252,1280,1366]){
    await page.setViewportSize({width:w,height:910});
    for(const view of ['about','loop','summary','adjudicate','prompt-lab','benchmarks']){
     await page.locator('button[data-view="'+view+'"]').click();
     await page.waitForSelector('body.view-'+view);
     await fit(view);
     if(view==='prompt-lab'){
       await page.locator('.lab-head [href="#policyEvolution"]').click();
       await page.waitForSelector('#policyGraphSvg');
       await fit('policy graph');
     }
     if (w===320 && ['about','loop'].includes(view)) await snap('small-'+view,'.hero');
     if(view==='about' && [768,1024].includes(w))await snap('tablet-'+w,'.hero');
     if(w===390 && view==='loop')await snap('small-history','#run-history');
    }
    console.log('Checked',w);
  }
  await page.setViewportSize({width:1440,height:950});
  for(const view of ['benchmarks','summary','adjudicate']){
   await page.click('button[data-view="'+view+'"]');
   const button=view==='benchmarks'?'#benchmarksTable details summary':'#'+view+'Table .experiment-detail-toggle';
   await page.locator(button).first().click();
   await snap('open-'+view,view==='benchmarks'?'#benchmarksTable':('#'+view+'Table .result-detail'));
   await fit(view+' details');
  }
  assert.deepEqual(errors,[]);
 }finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
