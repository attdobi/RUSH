const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const source = readFileSync(join(__dirname, '../web/tree-images.js'), 'utf8');

const row = (n, truth, answers, label = answers.endsWith('y') ? 'flag' : 'no_flag', judge = 'luna') => {
  const nodes = ['r'];
  [...answers].forEach(a => nodes.push(`${nodes.at(-1)}.${a}`));
  return {id:`hr1_validation_00${n}`,src:`pictures/${n}.png`,judge,truth,label,leaf:nodes.at(-1),
    path:[...answers].map((a,i)=>({node:nodes[i],answer:a==='y'?'yes':'no',p:.8,reason:i?null:'Two <loops>.'}))};
};
const SETS = {
  t1:[row(1,'flag','yy'),row(2,'no_flag','yy'),row(3,'no_flag','n'),row(4,'flag','n',null)],
  t2:[row(1,'flag','yn'),row(2,'no_flag','yn'),row(3,'no_flag','n'),row(4,'flag','y')]
};

function page({traced=['t1','t2'], fail=0} = {}) {
  const calls = [], seen = {changed:0, closed:[]};
  let version = {name:'t1'}, playing = false;
  const scope = {window:{rushApiGetJson:async url=>{
    calls.push(url);
    if (calls.length <= fail) throw Error('offline');
    return {images:structuredClone(SETS[url.split('/').at(-1)])};
  }}};
  runInNewContext(source, scope);
  const images = scope.window.rushTreeImages({
    esc:v=>String(v).replace(/</g,'&lt;'), icons:{close:'',prev:'',next:''}, label:v=>v, judge:v=>v,
    answer:v=>v === 'yes' ? 'Yes' : 'No', number:()=>1, question:id=>`Question at ${id}`,
    version:()=>version, playing:()=>playing, changed:()=>{seen.changed+=1;}, closed:from=>seen.closed.push(from)
  });
  images.reset('texp-1',traced);
  const click = dataset => images.click({dataset});
  const settle = () => new Promise(resolve=>setImmediate(resolve));
  return {images, calls, seen, click, settle, show:name=>{version={name};}, play:on=>{playing=on;}};
}
const shown = html => [...html.matchAll(/data-tv-image="hr1_validation_00(\d) /g)].map(m=>m[1]).join('');

test('nothing is loaded before somebody asks, then the wrong images come first',async()=>{
  const {images,calls,click,settle}=page();
  assert.match(images.block('r'),/Show the validation images here/);
  assert.equal(calls.length,0);
  assert.equal(click({tvImages:'ask'}),true);
  assert.match(images.block('r'),/Loading/);
  await settle();
  assert.deepEqual(calls,['/api/tree-experiments/texp-1/images/t1']);
  const root=images.block('r');
  assert.match(root,/All 4 images start here\. <b>2<\/b> get a wrong label in the end, shown first\./);
  assert.equal(shown(root),'2413');
  assert.match(images.block('r.y'),/2 of 4 images come through here\. <b>1<\/b> gets a wrong label in the end/);
  assert.match(images.block('r.n',true),/2 of 4 images end here\. <b>1<\/b> gets a wrong label, shown first/);
  assert.match(images.block('r.y.n',true),/None of the 4 images end here/);
  assert.equal(calls.length,1);
});

test('an image shows its label, every answer and the way to the next one',async()=>{
  const {images,click,settle,seen,show}=page();
  click({tvImages:'ask'}); images.block('r'); await settle();
  assert.equal(images.leaf(),null);
  click({tvImage:'hr1_validation_002 luna',tvFrom:'r.y'});
  assert.equal(images.leaf(),'r.y.y');
  let card=images.card();
  assert.match(card,/hr1_validation_002/);
  assert.match(card,/>Wrong<.*The tree says<\/dt><dd>flag<.*Its label<\/dt><dd>no_flag</s);
  assert.match(card,/data-tv-node="r"[^>]*>.*Question at r<.*is-yes">Yes<small>80%<.*<q>Two &lt;loops>\.<\/q>.*Question at r\.y</s);
  assert.match(card,/data-by="-1" disabled.*1 of 2/s);
  click({tvImages:'step',by:'1'});
  card=images.card();
  assert.match(card,/hr1_validation_001.*>Right<.*data-by="1" disabled.*2 of 2/s);
  // The same image in another version of the tree, once its paths are there.
  show('t2');
  assert.equal(images.card(),'');
  await settle();
  assert.equal(images.leaf(),'r.y.n');
  // A version without a record of the paths says nothing, and the image comes back after it.
  show('k3');
  assert.equal(images.card()+images.block('r'),'');
  show('t1');
  assert.equal(images.leaf(),'r.y.y');
  click({tvImages:'close'});
  assert.deepEqual(seen.closed,['r.y']);
  assert.equal(images.card(),'');
});

test('an unanswered question has no label, and playing or an old run shows no images',async()=>{
  const {images,click,settle,play}=page();
  click({tvImages:'ask'}); images.block('r'); await settle();
  click({tvImage:'hr1_validation_004 luna',tvFrom:'r.n'});
  assert.match(images.card(),/>Wrong<.*<dd>No answer</s);
  images.leave();
  assert.equal(images.card(),'');
  play(true);
  assert.equal(images.block('r'),'');
  assert.equal(page({traced:null}).images.block('r'),'');
  assert.equal(click({tvNode:'r'}),false);
});

test('a failed load can be tried again',async()=>{
  const {images,calls,click,settle}=page({fail:1});
  click({tvImages:'ask'}); images.block('r'); await settle();
  assert.match(images.block('r'),/could not be loaded.*Try again/s);
  images.block('r');
  assert.equal(calls.length,1);
  click({tvImages:'retry'}); images.block('r'); await settle();
  assert.match(images.block('r'),/All 4 images/);
});
