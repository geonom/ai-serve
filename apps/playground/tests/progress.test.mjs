// node --test tests/progress.test.mjs -- feedback during long steps (static/progress.js) and plain words for a
// plugin that can't serve (static/apierror.js). Owner's Mac test 2026-12-08: "WhisperX transcribes…" and nothing more --
// no time, no bar; one couldn't tell whether anything happened.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const req = createRequire(import.meta.url);
req('../static/i18n.js');
const errorText = req('../static/apierror.js');
const W = req('../static/progress.js');

test('the running time reads like a clock', () => {
    assert.equal(W.clock(0), '0:00');
    assert.equal(W.clock(7.9), '0:07');
    assert.equal(W.clock(83), '1:23');
    assert.equal(W.clock(3723), '1:02:03');
    assert.equal(W.clock(-5), '0:00');
    assert.equal(W.runningFor(83), 'running for 1:23');
});

test('loading progress in MB, as far as the plugin knows it', () => {
    assert.equal(W.loadingText({ what: 'WhisperX medium', done_mb: 897.4, total_mb: 1500 }), 'loading WhisperX medium … 897 of 1500 MB');
    assert.equal(W.loadingText({ what: 'WhisperX medium', done_mb: 897.4, total_mb: null }), 'loading WhisperX medium … 897 MB');
    assert.equal(W.loadingText({ what: 'WhisperX medium' }), 'loading WhisperX medium …');
    assert.equal(W.loadingText({ what: '', done_mb: null }), 'loading a model …');
    assert.equal(W.loadingText({ what: 'LTX', done_mb: 9216, total_mb: 20480 }), 'loading LTX … 9.0 of 20.0 GB');
    assert.equal(W.loadingText({ what: 'Iris', message: 'unpacking' }), 'loading Iris … · unpacking');
});

test('a bar only when the whole is known', () => {
    assert.equal(W.loadingFraction({ done_mb: 750, total_mb: 1500 }), 0.5);
    assert.equal(W.loadingFraction({ done_mb: 2000, total_mb: 1500 }), 1);
    assert.equal(W.loadingFraction({ done_mb: 750, total_mb: null }), null);
    assert.equal(W.loadingFraction({ done_mb: 750, total_mb: 0 }), null);
    assert.equal(W.loadingFraction(null), null);
    // jobs report 0..1 (video, audio) or percent (ComfyUI)
    assert.equal(W.jobFraction(0.25), 0.25);
    assert.equal(W.jobFraction(40), 0.4);
    assert.equal(W.jobFraction(250), 1);
    assert.equal(W.jobFraction(null), null);
    assert.equal(W.jobFraction('x'), null);
});

test('the loading plugin of the asked capability is picked', () => {
    const plugins = [
        { id: 'tts-serve', name: 'TTS', capabilities: ['tts'], loading: { what: 'Chatterbox' } },
        { id: 'stt-serve', name: 'STT', capabilities: ['stt'], loading: null },
        { id: 'comfyui', name: 'ComfyUI', capabilities: ['image', 'video'], loading: { what: 'LTX' } },
    ];
    assert.equal(W.pickLoading(plugins, 'stt'), null);
    assert.equal(W.pickLoading(plugins, 'tts').loading.what, 'Chatterbox');
    assert.equal(W.pickLoading(plugins, ['video']).name, 'ComfyUI');
    assert.equal(W.pickLoading(plugins, null), null);       // no capability: nothing to match
    assert.equal(W.pickLoading(null, 'tts'), null);
});

test("the gateway's plugin state header, only on 503", () => {
    const { pluginState } = errorText;
    assert.equal(pluginState(503, 'busy'), 'busy');
    assert.equal(pluginState(503, ' Port_Taken '), 'port_taken');
    assert.equal(pluginState(503, 'down'), 'down');
    assert.equal(pluginState(503, 'weird'), null);
    assert.equal(pluginState(503, null), null);
    assert.equal(pluginState(500, 'down'), null);
});

test('down and port_taken become plain words, the raw message stays for the log', () => {
    const raw = 'Transcription runs in stt-serve, which is not reachable. Start it in Apps & Services or check its log.';
    const down = errorText.friendly(503, raw, 'down');
    assert.match(down.text, /not running and could not be started/);
    assert.equal(down.details, raw);
    assert.equal(down.retry, false);
    const taken = errorText.friendly(503, raw, 'port_taken');
    assert.match(taken.text, /another program/);
    const busy = errorText.friendly(503, raw, 'busy');
    assert.match(busy.text, /still getting ready/i);
    assert.equal(busy.retry, true);
    // without the header: as before
    assert.match(errorText.friendly(503, raw).text, /starting or not running/);
});

test('Retry-After: seconds within bounds, anything else a calm default', () => {
    assert.equal(W.retryAfterS('7'), 7);
    assert.equal(W.retryAfterS('0'), 1);
    assert.equal(W.retryAfterS('3600'), 30);
    assert.equal(W.retryAfterS('Wed, 21 Oct 2026 07:28:00 GMT'), 5);
    assert.equal(W.retryAfterS(null), 5);
});

function answer(status, headers = {}) {
    const h = Object.fromEntries(Object.entries(headers).map(([k, v]) => [k.toLowerCase(), v]));
    return { status, ok: status < 400, headers: { get: k => h[k.toLowerCase()] ?? null } };
}

test('busy: no error -- wait as long as the gateway asks, then send again', async () => {
    const answers = [answer(503, { 'X-AI-Serve-Plugin-State': 'busy', 'Retry-After': '3' }),
                     answer(503, { 'X-AI-Serve-Plugin-State': 'busy', 'Retry-After': '4' }), answer(200)];
    const slept = [], told = [];
    let sent = 0;
    const r = await W.sendRetrying(async () => answers[sent++], { onBusy: s => told.push(s), sleep: async ms => slept.push(ms) });
    assert.equal(r.status, 200);
    assert.equal(sent, 3);
    assert.deepEqual(told, [3, 4]);
    assert.deepEqual(slept, [3000, 4000]);
});

test('down, port_taken and other errors are not retried', async () => {
    for (const a of [answer(503, { 'X-AI-Serve-Plugin-State': 'down' }), answer(503, { 'X-AI-Serve-Plugin-State': 'port_taken' }),
                     answer(503), answer(507), answer(500)]) {
        let sent = 0;
        const r = await W.sendRetrying(async () => { sent++; return a; }, { sleep: async () => { throw new Error('no sleep'); } });
        assert.equal(r, a);
        assert.equal(sent, 1);
    }
});

test('busy for too long: the last answer is given back (the page then says so)', async () => {
    const busy = answer(503, { 'X-AI-Serve-Plugin-State': 'busy', 'Retry-After': '10' });
    let sent = 0;
    const r = await W.sendRetrying(async () => { sent++; return busy; }, { sleep: async () => {}, maxWaitS: 25 });
    assert.equal(r, busy);
    assert.equal(sent, 4);   // waited 10 + 10 + 10 >= 25, then gave up
});

test('stopped by the page while waiting: no further try', async () => {
    const busy = answer(503, { 'X-AI-Serve-Plugin-State': 'busy', 'Retry-After': '2' });
    let sent = 0;
    const signal = { aborted: false };
    const r = await W.sendRetrying(async () => { sent++; return busy; },
                                   { sleep: async () => { signal.aborted = true; }, signal });
    assert.equal(r, busy);
    assert.equal(sent, 1);
});

test('every text of the waiting line has German', async () => {
    const { readFileSync } = await import('node:fs');
    const de = readFileSync(new URL('../static/i18n.de.js', import.meta.url), 'utf8');
    for (const k of [...W.TEXTS, ...errorText.STATE_TEXTS]) assert.ok(de.includes(JSON.stringify(k) + ':'), k);
});
