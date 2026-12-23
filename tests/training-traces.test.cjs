const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const scoped = require('./scope.cjs');
const scripts=['trace-metrics','training-traces'].map(f=>readFileSync(join(__dirname,'../web/'+f+'.js'),'utf8'));
const tick=()=>new Promise(resolve=>setImmediate(resolve));

function study(demo='genai', tree=false) {
  const vote=(model,right)=>({model,label:right?'1':'0',confidence:.9,reason:'<cue>'});
  const images=Array.from({length:tree?80:200},(_,n)=>{
    const before=[vote('luna',n!==1),vote('gemini',true)];
    const after=[vote('luna',n!==2)];
    if (!tree) {
      before.push(vote('haiku',n!==1));
      after.push(vote('gemini',true),vote('haiku',n!==2));
    }
    return {id:n+1,iteration:1,gold:'1',shown:n===1,thumb:'https://invalid.example/',
      before,attempts:[{attempt:1,method:'random',shown_by:['luna'],rule:'<rule>',after}]};
  });
  return {schema:1,demo,run:tree?'tree':demo==='genai'?21:15,experiment_id:'test',runs:[],images};
}

function setup(respond, demo='genai') {
  const events={}, fields={}, calls=[], lab={dataset:{labMode:'tree'}};
  const field=id=>fields[id] || (fields[id]={
    id,dataset:{},value:'',innerHTML:'',matches:()=>true,closest(){return this;},focus(){},
    replaceChildren(){this.innerHTML='';},insertAdjacentHTML(_,s){this.innerHTML+=s;},
    setAttribute(k,v){this[k]=v;},addEventListener(){},showModal(){this.open=true;},close(){this.open=false;}
  });
  const host={
    dataset:{},querySelector:id=>fields[id.slice(1)],
    set innerHTML(s) {
      this.markup=s;
      for (const k in fields) delete fields[k];
      for (const [,id] of s.matchAll(/id="(tt\w+)"/g)) field(id);
      for (const [,id,v] of s.matchAll(/<select id="(tt\w+)"[^>]*><option value="([^"]+)"/g)) field(id).value=v;
    },
    addEventListener(k,v){events[k]=v;}
  };
  const context={
    window:{...scoped('?archive=1'),rushActiveDemo:()=>({id:demo}),addEventListener(k,v){events[k]=v;}},
    document:{querySelector:id=>id==='#trainingTraces'?host:lab},
    MutationObserver:class {constructor(fn){events.observe=fn;} observe(){}},
    TextEncoder,AbortController,btoa,
    fetch:async (url,options)=>{calls.push({url,options});return respond(url);}
  };
  for(const src of scripts)runInNewContext(src,context);
  const click=async id=>{events.click({target:field(id)}); await tick();};
  const change=async (id,v)=>{const target=field(id);target.value=v;events.change({target});await tick();};
  function visit(){lab.dataset.labMode='history';events.observe();}
  function enter(){
    field('ttUser').value='test';
    field('ttCode').value='é';
    return click('ttUnlock');
  }
  return {fields,host,events,visit,enter,calls,click,change,field};
}

const ok=doc=>({ok:true,status:200,json:async()=>doc});

test('private traces wait for unlock, refuse wrong datasets and clear stale requests',async()=>{
  let finish;
  const h=setup(()=>new Promise(resolve=>{finish=resolve;}));
  assert.equal(h.host.markup,undefined);
  h.visit();
  assert.equal(h.host.dataset.state,'locked');
  assert.equal(h.calls.length,0);
  await h.enter();
  assert.equal(h.calls.length,1);
  const {url,options}=h.calls[0];
  assert.equal(url,'/api/training-traces?study=genai');
  assert.equal(options.method,'GET');
  assert.equal(options.cache,'no-store');
  assert.equal(options.redirect,'error');
  assert.equal(options.mode,'same-origin');
  assert.equal(options.headers.Authorization,'Basic '+Buffer.from('test:é').toString('base64'));
  await h.click('ttLock');
  assert.ok(options.signal.aborted);
  finish(ok(study()));
  await tick();
  assert.equal(h.host.dataset.state,'locked');
  await h.enter();
  finish(ok(study('mnist')));
  await tick();
  assert.equal(h.host.dataset.state,'unavailable');
  assert.ok(!h.fields.ttGrid);
});

test('rejected credentials never enter the markup or a follow-up request', async()=>{
  const h=setup(()=>({status:401,ok:false}));
  h.visit();
  await h.enter();
  assert.equal(h.host.dataset.state,'locked');
  assert.equal(h.fields.ttCode.value,'');
  assert.doesNotMatch(h.host.markup,/Basic |é/);
  h.events.observe();
  assert.equal(h.calls.length,1);
});

test('sort by difficulty, inspect paired panel votes, show matching tree comparisons and lock', async()=>{
  const h=setup(url=>ok(study('genai',url.endsWith('=tree'))));
  h.visit();
  await h.enter();
  assert.equal(h.host.dataset.state,'ready');
  assert.match(h.fields.ttGrid.innerHTML,/^<button[^]*?#2<\/span>/);
  assert.match(h.fields.ttTotals.innerHTML,/200 images.*1 fixed.*1 lost/s);
  assert.doesNotMatch(h.fields.ttGrid.innerHTML,/invalid\.example/);
  h.field('card').dataset.ttImage='0';
  await h.click('card');
  assert.equal(h.fields.ttTitle.textContent,'Image #2');
  assert.match(h.fields.ttDetail.innerHTML,/&lt;cue&gt;/);
  assert.doesNotMatch(h.fields.ttDetail.innerHTML,/<rule>|<cue>/);
  await h.click('ttClose');
  await h.change('ttFilter','sent');
  assert.equal(h.fields.ttGrid.innerHTML.match(/data-tt-image/g).length,1);
  await h.change('ttStudy','tree');
  assert.match(h.fields.ttTotals.innerHTML,/80 images.*Luna.*1 fixed.*1 lost/s);
  await h.change('ttWho','gemini');
  assert.match(h.fields.ttTotals.innerHTML,/No split kept/);
  assert.equal(h.calls.length,2);
  h.events.pagehide();
  assert.equal(h.host.dataset.state,'locked');
  assert.ok(!h.fields.ttGrid);
});

test('digit study cannot be switched to the tree or another area', async()=>{
  const h=setup(()=>ok(study('mnist')), 'mnist');
  h.visit();
  await h.enter();
  assert.equal(h.host.dataset.state,'ready');
  assert.equal(h.fields.ttStudy.hidden,true);
  await h.change('ttStudy','tree');
  assert.equal(h.calls.length,1);
  assert.equal(h.calls[0].url,'/api/training-traces?study=mnist');
});
