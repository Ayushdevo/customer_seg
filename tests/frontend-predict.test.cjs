const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');
const { test } = require('node:test');
const script = readFileSync('public/index.html', 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];

/** Run the actual dashboard submit handler with controllable API responses. */
function fixture(response) {
  const fields = new Map();
  const element = id => {
    if (!fields.has(id)) fields.set(id, {style:{}, value:'1', addEventListener(name, handler) { this[name]=handler; }});
    return fields.get(id);
  };
  let captured;
  runInNewContext(script, {
    document:{getElementById:element}, AbortController, setTimeout, clearTimeout,
    fetch: async (_url, options) => { captured = JSON.parse(options.body); return response; },
  });
  return {element, submit: () => element('form').submit({preventDefault() {}}), payload: () => captured};
}

test('dashboard handles malformed or missing result data and restores the submit button', async () => {
  for (const [response, message] of [
    [{ok:true, status:200, json:async()=>null}, /usable segment/],
    [{ok:false, status:502, json:async()=>{throw new Error('malformed');}}, /unreadable response \(HTTP 502\)/],
    [{ok:false, status:429, json:async()=>null}, /Prediction failed \(HTTP 429\)/],
  ]) {
    const f = fixture(response);
    await f.submit();
    assert.match(f.element('status').textContent, message);
    assert.equal(f.element('submit').disabled, false);
    assert.equal(f.element('results').style.display, 'none');
  }
});

test('blank numeric inputs cannot accidentally become zero-valued predictions', async () => {
  const f = fixture({ok:true, status:200, json:async()=>({label:'The VIPs', profile:'Profile'})});
  f.element('recency').value = '';
  await f.submit();
  assert.match(f.element('status').textContent, /nonnegative number/);
  assert.equal(f.payload(), undefined);
  f.element('recency').value = '0';
  await f.submit();
  assert.equal(f.payload().recency, 0);
  assert.equal(f.element('label').textContent, 'The VIPs');
});
