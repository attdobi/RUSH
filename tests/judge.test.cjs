const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const read = name => JSON.parse(fs.readFileSync(path.join(__dirname,'../web/',name+'.json'), 'utf8'));
const data = read('luna-audit');

test('prompt contrasts stay paired with the detailed judge and all requests are accounted for', () => {
  assert.equal(data.passes.length, 24);
  assert.equal(new Set(data.passes.map(r=>r.run_id)).size, 24);
  const total = field => data.passes.reduce((s,r) => s+r[field],0);
  assert.equal(total('requests'), 660);
  assert.equal(total('normal_stops'), 460);
  assert.equal(total('unanswered'), 0);
  assert.ok(Math.abs(total('cost_usd')-data.cost_usd)<1e-8);
  for (const r of data.passes) {
    const prefix = r.key.match(/^(gemini_|haiku_)/)?.[0] || '';
    const base = data.passes.find(x=>x.key===prefix+'standard');
    assert.equal(r.correct, 100+r.caught-r.false_alarms);
    assert.equal(r.correct, base.correct+r.fixed-r.broken);
    assert.equal(r.attempts,r.requests);
  }
  const cold = data.passes.find(r => r.key === 'cold');
  assert.equal(cold.cached_tokens, 0);
  assert.equal(cold.write_tokens, 0);
  assert.ok(data.passes.find(r => r.key === 'warm').cached_tokens > 0);
});

test('the changed worker has its own run and distinct panel totals', () => {
  const panel = key => data.panel.find(r => r.key === key);
  assert.equal(panel('standard').correct,169);
  assert.equal(panel('apply').correct,193);
  assert.equal(panel('apply').fixed,24);
  assert.equal(panel('apply').broken,0);
  const repeat = data.release.rows.find(r=>r.model === 'panel');
  assert.equal(repeat.correct,188);
  assert.equal(repeat.correct, panel('apply').correct + repeat.fixed - repeat.broken);
  assert.equal(data.release.rows.length,4);
  assert.ok(data.release.rows.every(r=>r.unanswered===0));
  assert.ok(!data.passes.some(r=>r.run_id===data.release.run_id));
  assert.doesNotMatch(JSON.stringify(data), /dev_golden_|sample_id|image_id|justification|repo_rel_path|data:image/);
});
