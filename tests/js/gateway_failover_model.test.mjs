/**
 * GatewayFailoverModel (gateway_failover_model.ts): on a gateway-failover
 * 400 about encrypted reasoning state, re-send the same turn once without
 * replayed reasoning items and item ids; retry only the exact generic gateway rejection unchanged.
 */

import { strict as assert } from 'node:assert';
import { spawnSync } from 'node:child_process';
import { describe, it } from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..', '..');
const tsxBin = path.join(repoRoot, 'runtime_runner', 'node_modules', '.bin', 'tsx');
const tsxSkip = fs.existsSync(tsxBin) ? undefined : 'runtime_runner/node_modules/.bin/tsx is not installed';

function runFixture(body) {
  const source = `
    import { GatewayFailoverModel, isGatewayStateError, stripGatewayState } from './agent-runner/src/gateway_failover_model.ts';
    ${body}
  `;
  const result = spawnSync(tsxBin, ['--input-type=module', '--eval', source], {
    cwd: path.join(repoRoot, 'runtime_runner'),
    encoding: 'utf-8',
    env: { ...process.env, NODE_NO_WARNINGS: '1' },
  });
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout.trim());
}

const INPUT = `[
  { role: 'user', content: 'solve' },
  { type: 'reasoning', id: 'rs_1', content: [], providerData: { encrypted_content: 'x' } },
  { type: 'function_call', id: 'fc_1', callId: 'c1', name: 'add', arguments: '{}' },
  { type: 'function_call_result', callId: 'c1', output: '3' },
]`;

describe('GatewayFailoverModel', { skip: tsxSkip }, () => {
  it('re-sends once without reasoning items or ids on a gateway state error', () => {
    const out = runFixture(`
      const calls = [];
      const inner = {
        async getResponse(req) {
          calls.push(req.input);
          if (calls.length === 1) throw new Error('400 The encrypted content for item *** could not be verified.');
          return { output: [], usage: {} };
        },
        getStreamedResponse() { throw new Error('unused'); },
      };
      const model = new GatewayFailoverModel(inner);
      await model.getResponse({ input: ${INPUT}, previousResponseId: undefined });
      console.log(JSON.stringify({ calls, recoveries: model.recoveries }));
    `);
    assert.equal(out.calls.length, 2);
    assert.equal(out.recoveries, 1);
    assert.equal(out.calls[0].length, 4);
    const retried = out.calls[1];
    assert.equal(retried.length, 3);
    assert.ok(retried.every((item) => item.type !== 'reasoning' && !('id' in item)));
    assert.equal(retried[1].callId, 'c1');
  });

  it('rethrows unrelated errors and a second gateway error', () => {
    const out = runFixture(`
      const run = async (messages) => {
        let n = 0;
        const inner = {
          async getResponse() { throw new Error(messages[Math.min(n++, messages.length - 1)]); },
          getStreamedResponse() { throw new Error('unused'); },
        };
        try { await new GatewayFailoverModel(inner).getResponse({ input: ${INPUT} }); return 'ok'; }
        catch (e) { return String(e.message).slice(0, 20) + '|' + n; }
      };
      console.log(JSON.stringify([
        await run(['429 rate limit']),
        await run(['400 The conversation context is not compatible with the available resources', '400 The conversation context is not compatible with the available resources']),
      ]));
    `);
    assert.deepEqual(out, ['429 rate limit|1', '400 The conversation|2']);
  });

  it('bounds unchanged retries across a state recovery and propagates persistent errors', () => {
    const result = runFixture(`
      const generic = '400 The request could not be completed.';
      const state = '400 The encrypted conversation context could not be validated.';
      globalThis.setTimeout = (fn, ms) => { waits.push(ms); fn(); };
      const waits = [];
      async function run(errors) {
        const calls = [];
        const model = new GatewayFailoverModel({ async getResponse(req) {
          calls.push(req);
          if (errors.length) throw new Error(errors.shift());
          return 'ok';
        }});
        let outcome;
        try { outcome = await model.getResponse({input: ${INPUT}}); }
        catch (e) { outcome = e.message; }
        return [outcome, calls.map(c => calls.indexOf(c)), model.recoveries];
      }
      console.log(JSON.stringify([await run([generic, state, generic]),
        await run([generic, generic, generic, generic]), waits]));
    `);
    assert.deepEqual(result, [
      ['ok', [0, 0, 2, 2], 1],
      ['400 The request could not be completed.', [0, 0, 0, 0], 0],
      [2000, 6000, 2000, 6000, 18000],
    ]);
  });

  it('replays an oversized item id by value, preserving both sides of the tool exchange', () => {
    const out = runFixture(`
      const msg = "400 Invalid 'input[4].id': string too long. Expected a string with maximum length 64, but got a string with length 424 instead.";
      const input = ${INPUT};
      input[2].id = 'x'.repeat(424);
      let calls = 0;
      const model = new GatewayFailoverModel({async getResponse(req) {
        if (++calls === 1) throw new Error(msg);
        return req.input;
      }});
      const after = await model.getResponse({input});
      console.log(JSON.stringify([calls, after, input[2].id.length,
        isGatewayStateError(msg.replace('.id', '.call_id')),
        isGatewayStateError(msg.replace('.id', '.arguments')),
        isGatewayStateError("400 Item 'msg_x' of type 'message' was provided without its required 'reasoning' item: 'rs_x'.")]));
    `);
    assert.deepEqual(out, [2, [
      { role: 'user', content: 'solve' },
      { type: 'function_call', callId: 'c1', name: 'add', arguments: '{}' },
      { type: 'function_call_result', callId: 'c1', output: '3' },
    ], 424, false, false, true]);
  });

  it('drops only rejected input status metadata once, without rewriting tool output or ids', () => {
    const out = runFixture(`
      const input = ${INPUT};
      input[2].status = 'completed';
      input[3].status = 'completed';
      input[3].output = JSON.stringify({status: 'must survive'});
      const msg = "400 Unknown parameter: 'input[1].status'. (request id: test)";
      const run = async (err, n, items=input) => {
        const calls = [];
        const model = new GatewayFailoverModel({async getResponse(req) {
          calls.push(req.input);
          if (calls.length <= n) throw new Error(err);
          return 'ok';
        }});
        let outcome;
        try { outcome = await model.getResponse({input:items}); }
        catch { outcome = 'failed'; }
        return [outcome,calls.length,calls[1],model.recoveries];
      };
      console.log(JSON.stringify([input,await run(msg,1),await run(msg,2),
        await run(msg.replace('.status', '.call_id'),1),await run(msg,1,${INPUT})]));
    `);
    const [before, success, persistent, unrelated, absent] = out;
    assert.equal(before[2].status, 'completed');
    assert.deepEqual(success, ['ok', 2, before.map(({status, ...rest}) => rest), 1]);
    assert.deepEqual(persistent.slice(0, 2), ['failed', 2]);
    assert.deepEqual(unrelated.slice(0, 2), ['failed', 1]);
    assert.deepEqual(absent.slice(0, 2), ['failed', 1]);
  });

  it('classifies only the gateway state messages', () => {
    const out = runFixture(`
      console.log(JSON.stringify([
        isGatewayStateError(new Error('400 The encrypted conversation context could not be validated.')),
        isGatewayStateError(new Error("400 Item 'fc_example' of type 'function_call' was provided without its required 'reasoning' item: 'rs_example'.")),
        isGatewayStateError(new Error("400 Missing output for function_call")),
        isGatewayStateError(new Error('400 invalid prompt')),
        stripGatewayState('plain string input'),
      ]));
    `);
    assert.deepEqual(out, [true, true, false, false, 'plain string input']);
  });
});
