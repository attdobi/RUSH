const {test}=require('node:test');
const assert=require('node:assert/strict');
const win={};
require('node:vm').runInNewContext(require('node:fs').readFileSync(require('node:path').join(__dirname,'../web/trace-metrics.js'),'utf8'),{window:win});
const {stats, paired, order}=win.rushTrace;
const votes=labels=>[...labels].map((label,i)=>({model:'m'+i,label,confidence:1}));

test('difficulty distinguishes consensus on a wrong label from a correct one',()=>{
  assert.equal(stats(votes('aaa'),'a').difficulty,0);
  assert.equal(stats(votes('bbb'),'a').difficulty,100);
  assert.equal(stats(votes('bbb'),'a').consensus,1);
  assert.equal(stats(votes('abb'),'a').consensus,2/3);
  assert.equal(stats([{label:'a',confidence:.2}],'a').difficulty,40);
  assert.equal(stats([{label:'b',confidence:.2}],'a').difficulty,60);
  assert.equal(stats([{label:'a',confidence:null}],'a').difficulty,null);
  assert.equal(stats([],'x').confidence,null);
});
test('a tie is a miss and only matched judges contribute to impact',()=>{
  const r=paired(votes('abc'),votes('aab'),'a');
  assert.equal(r.panel,1);
  assert.equal(r.fixed,1);
  assert.equal(r.lost,0);
  const neutral=paired(votes('aba'),votes('baa').reverse(),'a');
  assert.equal(neutral.panel,0);
  assert.equal(neutral.impact,2);
  assert.equal(neutral.net,0);
  const one=paired(votes('ab'),votes('b'),'a');
  assert.equal(one.lost,1);
  assert.equal(one.panel,-1);
  assert.equal(paired(votes('a'),votes('aa'),'a'),null);
  assert.equal(paired(votes('a'),[],'a'),null);
});
test('unknown scores last, stable original order on ties',()=>{
  const a=[{id:1,difficulty:null},{id:3,difficulty:50},{id:2,difficulty:50},{id:4,difficulty:90}];
  assert.deepEqual(order(a,'difficulty').map(r=>r.id),[4,2,3,1]);
  assert.deepEqual(a.map(r=>r.id),[1,3,2,4]);
});
