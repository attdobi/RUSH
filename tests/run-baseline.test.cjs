const {test}=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const {runInNewContext}=require('node:vm');
const scoped = require('./scope.cjs');
const script=readFileSync(join(__dirname,'../web/run-baseline.js'),'utf8');

const score=(correct,recall,fpr,undecided=0)=>({n:200,correct,recall,fpr,undecided});
const record=()=>({
  area:'Generative_AI', experiment_id:'test', status:'completed',
  base_version:'v0.0', current_version:'v0.0', cold_start:true, test_mode:'fixed', test_n:200,
  cycles:[{k:0,status:'baseline',validation_panel:score(190,.98,.08)}]
});
function display(run,same=true) {
  const host={}, listeners={};
  const window={
    ...scoped(), rushRunContext:{state:'ready',run:{id:'test'}},
    rushRunAudit:{run:()=>run,area:()=>run.area,policyName:v=>`rules at ${v}`,panelLeftOut:()=>({same:()=>same})},
    addEventListener:(type,fn)=>listeners[type]=fn
  };
  runInNewContext(script,{window, document:{getElementById:id=>id==='runBaseline'?host:null}});
  return {host,window,listeners};
}

test('uses the retained version and initial votes, never a rejected draft, recheck or benchmark',()=>{
  const r=record();
  r.current_version='v22.2';
  r.cycles.push(
    {k:1,status:'accepted',new_version:'v22.1',validation_panel:score(191,.98,.07)},
    {k:2,status:'accepted',new_version:'v22.2',validation_panel:score(193,.97,.04),
     gate:{rule:{anchor:{recall_candidate:.99}}}},
    {k:3,status:'skipped',validation_panel:score(200,1,0)});
  r.benchmark={system:score(199,.99,0)};
  const html=display(r).host.innerHTML;
  assert.match(html,/The simple question → rules at v22.2/);
  assert.match(html,/190<\/td><td>193<\/td>\s*<td class="better">\+3/);
  assert.match(html,/98%<\/td><td>97%<\/td>\s*<td class="worse">−1 pp/);
  assert.match(html,/8%<\/td><td>4%<\/td>\s*<td class="better">−4 pp/);
  assert.doesNotMatch(html,/99%|100%|>199</);
  assert.doesNotMatch(display(r,false).host.innerHTML,/<table/);
  r.cycles[0].metrics={test:{system:{},judgeA:{}}};
  r.cycles[2].metrics={test:{system:{},judgeB:{}}};
  assert.doesNotMatch(display(r).host.innerHTML,/<table/);
});

test('no retained edits means unchanged, not a repeat reading',()=>{
  const r=record();
  r.cycles.push({k:1,status:'skipped',validation_panel:score(187,.91,.04)});
  const html=display(r).host.innerHTML;
  assert.match(html,/No edits kept/);
  assert.match(html,/190<\/td><td>190/);
  assert.equal((html.match(/0 pp/g)||[]).length,2);
  assert.doesNotMatch(html,/>187</);
});

test('historical GenAI scores use the positive class and identify the earlier policy',()=>{
  const r=record();
  r.base_version=r.current_version='v0.1';
  r.cycles=[{k:0,metrics:{test:{system:{n:200,accuracy:.855,macro_recall:.855,
    macro_fpr:.145,per_class:{gen_ai:{recall:.73,fpr:.02}}}}}}];
  const html=display(r).host.innerHTML;
  assert.match(html,/Rules from an AI draft/);
  assert.match(html,/>171</);
  assert.match(html,/>73%</);
  assert.match(html,/>2%</);
  assert.doesNotMatch(html,/simple question|85.5%/i);
});

test('historical ties use step 1 feedback for step 0 rates on all images',()=>{
  const r=record();
  r.area='MNIST_Digits';
  r.gate_basis='all';
  r.cycles=[{k:0,metrics:{test:{system:{n:198,accuracy:.979798,macro_recall:.979737,macro_fpr:.002247}}}},
    {k:1,status:'skipped',drafter_feedback:{edit_history_rows:0,current_recall:.97,current_fpr:.002222}}];
  const html=display(r).host.innerHTML;
  assert.match(html,/>194</);
  assert.match(html,/>97%</);
  assert.match(html,/0.222%/);
  assert.match(html,/Undecided.*2 → 2/);
  r.gate_basis='common';
  assert.doesNotMatch(display(r).host.innerHTML,/<table/);
});

test('incompatible or incomplete records never produce deltas',()=>{
  for(const change of [
    {cycles:[null]}, {test_mode:'resample'}, {test_mode:undefined}, {corrupt_labels:.1}, {dry_run:true},
    {splits:{test_ids:['duplicate','duplicate']}}, {current_version:'v8.1'},
    {cycles:[{k:0,validation_panel:score(199,.96,.02,2)}]},
    {cycles:[{k:0,validation_panel:score(194,NaN,.03)}]},
    {cycles:[{k:0,validation_panel:score(194,.98,.04)},{k:1,status:'accepted',new_version:'v9.1'}],current_version:'v9.1'}
  ]) assert.doesNotMatch(display({...record(),...change}).host.innerHTML,/<table/);
  assert.equal(display({...record(),base_version:'<b>fake</b>'}).host.hidden,true);
});

test('refresh during an open run and clear on context changes',()=>{
  const r=record();
  r.status='running';
  r.cycles=[];
  const {host,listeners,window}=display(r);
  assert.match(host.innerHTML,/Waiting/);
  r.cycles=record().cycles;
  listeners['rush-audit-refresh']();
  assert.match(host.innerHTML,/Current/);
  assert.match(host.innerHTML,/No edits kept yet/);
  window.rushRunContext.run.id='other';
  listeners['rush-run-changed']();
  assert.equal(host.hidden,true);
  assert.equal(host.innerHTML,'');
});

test('published comparisons remain separate from archived runs in either loading order',()=>{
  for (const search of ['', '?run=test']) {
    const nodes={runBaseline:{},studyBaseline:{},previousRunRecords:{open:false}};
    const r={...record(),cold_start:false,base_version:'v0.1',current_version:'v0.1'};
    const listeners={};
    const window={...scoped(search),rushRunAudit:{run:()=>r,area:()=>r.area},addEventListener:(type,fn)=>listeners[type]=fn};
    runInNewContext(script,{window, URLSearchParams, location:{search}, document:{getElementById:id=>nodes[id]}});
    const publish=()=>window.rushPublishedBaseline(
      {area:r.area,n:200,run_number:21,steps:[{kept:false}]},score(195,.98,.03));
    if (!search) publish();
    window.rushRunContext={state:'ready',run:{id:'test'}};
    listeners['rush-run-changed']();
    if (search) publish();
    assert.equal(nodes.previousRunRecords.open,Boolean(search));
    assert.equal(nodes.studyBaseline.hidden,Boolean(search));
    assert.match(nodes.studyBaseline.innerHTML,/Run 21/);
    assert.doesNotMatch(nodes.studyBaseline.innerHTML,/190/);
    Object.assign(r,record());
    listeners['rush-run-changed']();
    assert.equal(nodes.studyBaseline.hidden,true);
    // The full record opens when a link names the run. A run the page chose itself stays folded.
    assert.equal(nodes.previousRunRecords.open,Boolean(search));
    assert.match(nodes.runBaseline.innerHTML,/190/);
  }
});

test('a run without steps shows one score and no comparison',()=>{
  const r=record();
  Object.assign(r,{k_max:0,area:'MNIST_Digits',cycles:[{k:0,status:'baseline',validation_panel:score(191,.955,.003444,3)}]});
  const html=display(r).host.innerHTML;
  assert.match(html,/The simple question · no learning/);
  assert.match(html,/Correct<\/th><td>191<\/td>/);
  assert.match(html,/Recall<\/th><td>95.5%<\/td>/);
  assert.match(html,/count as misses \(3\)/);
  assert.doesNotMatch(html,/Step 0|Final|No edits kept|Change/);
  r.status='running';
  assert.match(display(r).host.innerHTML,/First reading/);
});
