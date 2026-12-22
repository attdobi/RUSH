const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {runInNewContext}=require('node:vm');
const {join}=require('node:path');

const read=file=>readFileSync(join(__dirname,'..','web',file),'utf8');
const study=name=>JSON.parse(read(name+'.json'));
async function render(demo, alter=()=>{}) {
  const extra={innerHTML:''}, review={innerHTML:''}, archived={innerHTML:''};
  const host={innerHTML:'',dataset:{},querySelector:s=>s==='#srExtra'?extra:review};
  const requests=[];
  runInNewContext(read('study-results.js'),{
    URL,location:{hash:''},window:{rushActiveDemo:()=>({id:demo})},
    document:{currentScript:{src:'https://example.test/web/study-results.js?v=rev'},
      getElementById:id=>({studyResults:host,archivedPrompts:archived})[id]||null},
    fetch:async (url,options)=>{
      const path=new URL(url);
      requests.push([path.origin,path.pathname,path.search,options.mode,options.method||'GET']);
      const data=JSON.parse(read(path.pathname.split('/').pop()));
      alter(data);
      return {ok:true,json:async()=>data};
    }
  });
  await new Promise(resolve=>setImmediate(resolve));
  return {host,extra,requests,review,archived};
}

test('GenAI separates retained score, paired gate, training and prompt checks',async()=>{
  const {host,extra,requests,archived}=await render('genai');
  assert.equal(host.dataset.ready,'true');
  assert.match(host.innerHTML,/195<\/strong> \/ 200/);
  assert.equal(host.innerHTML.match(/<i class="sr-ok"/g).length,195);
  assert.equal(host.innerHTML.match(/<i class="sr-miss"/g).length,2);
  assert.equal(host.innerHTML.match(/<i class="sr-flag"/g).length,3);
  for (const text of ['195 → 193','98% → 93%','3% → 0%','4 fixed · 6 newly wrong',
    '193 → 190','3 fixed · 6 newly wrong','9</b> drafts','0</b> kept']) assert.ok(host.innerHTML.includes(text),text);
  // The prompt test used the hand-written graph, so it stands in the archive.
  assert.match(archived.innerHTML,/39% to 78%.*from 1 to 3/s);
  assert.doesNotMatch(extra.innerHTML,/39% to 78%/);
  assert.match(extra.innerHTML,/164\/200.*127.*177.*100/);
  assert.deepEqual(requests,['cold-expanded','training-impact','tree-study','luna-audit'].map(name=>
    ['https://example.test','/web/'+name+'.json','?v=rev','same-origin','GET']));
});

test('MNIST uses separate rechecks, panel ties and no GenAI comparisons',async()=>{
  const {host,extra,requests,archived}=await render('mnist');
  assert.equal(host.dataset.ready,'true');
  for (const text of ['194</strong> / 200','4 wrong digits','2 ties','195 → 197','194 → 192',
    '195 → 194','0.222% → 0.167%','Ties 1 → 3','8</b> drafts']) assert.ok(host.innerHTML.includes(text),text);
  assert.equal(extra.innerHTML+archived.innerHTML,'');
  assert.equal(requests.length,2);
  assert.match(requests[0][1],/digit-expanded/);
});

test('scope and estimates stay explicit, including both datasets in the final subtotal',async()=>{
  const {host}=await render('genai');
  const total=study('digit-expanded').cost_usd+study('cold-expanded').cost_usd+study('tree-study').studies[0].cost_usd;
  assert.ok(host.innerHTML.includes('$'+total.toFixed(2)));
  assert.match(host.innerHTML,/up to these studies · \$51\.52 across both datasets/);
  assert.match(host.innerHTML,/benchmark stayed closed/);
  assert.match(host.innerHTML,/earlier validation images/);
});

test('stale data cannot imply a retained score and off-area loads are skipped',async()=>{
  const broken=await render('genai',r=>r.steps[0].kept=true);
  assert.equal(broken.host.dataset.ready,undefined);
  assert.match(broken.host.textContent,/unavailable/);
  const hidden=await render('unknown');
  assert.deepEqual(hidden.requests,[]);
});

test('training errors and gate feedback stay paired with each dataset', async()=>{
  for(const [demo,seen,low,unanimous] of [['genai',7,3,4],['mnist',5,3,1]]) {
    const {review}=await render(demo);
    for (const text of [seen+' / '+seen,low+' / '+seen,'agreed on '+unanimous+' of '+seen,'steps 2–5']) {
      assert.ok(review.innerHTML.includes(text),text);
    }
    assert.equal(review.innerHTML.match(/scope="row"/g).length,5);
  }
  const {host,review}=await render('genai',r=>{if(r.steps)r.steps[2].feedback_verified=false;});
  assert.equal(host.dataset.ready,'true');
  assert.match(review.textContent,/unavailable/);
});
