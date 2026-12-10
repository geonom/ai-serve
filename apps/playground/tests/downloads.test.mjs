// node --test tests/downloads.test.mjs -- what a page can still download (static/downloads.js), and the overview's hint
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const req = createRequire(import.meta.url);
req('../static/i18n.js');
const D = req('../static/downloads.js');
const R = req('../static/overview.js');

const ITEMS = [
    { plugin: 'sd-serve', id: 'iris-turbo', label: 'Iris-3B Turbo', capability: 'image', state: 'missing', size_mb: 5300 },
    { plugin: 'tts-serve', id: 'chatterbox', label: 'Chatterbox', capability: 'tts', state: 'downloading', size_mb: 6500, done_mb: null },
    { plugin: 'tts-serve', id: 'ready', label: 'Ready', capability: 'tts', state: 'installed', size_mb: 1 },
];

test('a page sees only its own missing items', () => {
    assert.deepEqual(D.missing(ITEMS, 'image').map(i => i.id), ['iris-turbo']);
    assert.deepEqual(D.missing(ITEMS, 'tts').map(i => i.id), ['chatterbox']);
    assert.equal(D.missing(ITEMS, 'stt').length, 0);
});

test('a page can narrow its offer to certain items (the layout page: only MOSS)', () => {
    const items = [...ITEMS, { plugin: 'image-serve', id: 'moss', capability: 'image', state: 'missing' },
                   { plugin: 'image-serve', id: 'z-image-turbo', capability: 'image', state: 'missing' }];
    assert.deepEqual(D.missing(items, 'image', ['moss', 'moss-bf16']).map(i => i.id), ['moss']);
    assert.deepEqual(D.missing(items, 'image').map(i => i.id), ['iris-turbo', 'moss', 'z-image-turbo']);
});

test('plugins that are not running show up for their capability', () => {
    const down = [{ plugin: 'comfyui', plugin_name: 'image-serve', capability: 'image', reason: 'still starting' },
                  { plugin: 'stt-serve', plugin_name: 'stt-serve', capability: 'stt', reason: 'x' }];
    assert.deepEqual(D.downFor(down, 'image').map(d => d.plugin), ['comfyui']);
    assert.deepEqual(D.downFor(down, false), []);
    assert.deepEqual(D.downFor(undefined, 'image'), []);
});

test('sizes and states read plainly', () => {
    assert.equal(D.sizeText(5300), '~5.2 GB');
    assert.equal(D.sizeText(700), '~700 MB');
    assert.equal(D.sizeText(null), '');
    assert.match(D.stateText(ITEMS[1]), /this can take a while/);
    assert.equal(D.stateText({ state: 'downloading', done_mb: 1024, size_mb: 5300 }), 'Downloading … 1 GB of 5.2 GB');
    assert.equal(D.stateText({ state: 'failed', error: 'disk full' }), 'Failed: disk full');
});

test('an unavailable overview card names what could be downloaded', () => {
    const c = Object.fromEntries(R.cards([], [], { tts: { available: true, engines: [] }, stt: null }, ITEMS).map(x => [x.tab, x]));
    assert.ok(c['image-gen'].facts.includes('Can be downloaded: Iris-3B Turbo'));
    assert.ok(c.speech.facts.includes('Can be downloaded: Chatterbox'));
    assert.ok(!c.gateway.facts.some(f => f.startsWith('Can be downloaded')));
});

// --- plugins a page suggests (ai-serve B4) --------------------------------------------------------------------------
const AVAIL = [
    { id: 'ai-serve-sd', state: 'missing' }, { id: 'ai-serve-image', state: 'unpublished' },
    { id: 'ai-serve-piper', state: 'installed' }, { id: 'ai-serve-tts', state: 'missing' },
];

test('a page suggests its plugins only when its ability is missing', () => {
    assert.deepEqual(D.suggest(AVAIL, [], 'image', D.PAGE_PLUGINS.image, false).map(p => p.id), ['ai-serve-sd', 'ai-serve-image']);
    assert.deepEqual(D.suggest(AVAIL, ['image'], 'image', D.PAGE_PLUGINS.image, false), []);        // some plugin provides it
    assert.deepEqual(D.suggest(AVAIL, ['image'], false, D.PAGE_PLUGINS['image-edit'], true).map(p => p.id), ['ai-serve-image']);
    assert.deepEqual(D.suggest(AVAIL, [], 'tts', D.PAGE_PLUGINS.tts, false).map(p => p.id), ['ai-serve-tts']);  // piper installed
    assert.deepEqual(D.suggest(AVAIL, [], 'stt', null, false), []);
});

test('the pages suggest only what the server lets through (playground/policy.py INSTALLABLE)', () => {
    const all = new Set(Object.values(D.PAGE_PLUGINS).flat());
    assert.deepEqual([...all].sort(), ['ai-serve-image', 'ai-serve-piper', 'ai-serve-sd', 'ai-serve-stt', 'ai-serve-tts']);
});

// owner 2026-12-08: an install offer was a small grey button in the side column, the rest of the page -- unusable
// without the plugin -- drew the eye. A page whose ability is missing puts the offer first and dims the rest.
test('a page dims the rest only while it offers a missing plugin', () => {
    assert.equal(D.blocksPage([]), false);
    assert.equal(D.blocksPage([{ id: 'ai-serve-stt', state: 'missing' }]), true);
    assert.equal(D.blocksPage(null), false);
});

// --- choosing the page's models (owner 2026-12-08: "Es braucht eine Auswahl, welche Modelle (basierend auf
// Empfehlungen vorausgewählt) genutzt werden sollten.") ----------------------------------------------------------------
const IMG = 'image-serve';
const TAGGED = [
    { plugin: IMG, id: 'z-image', label: 'Z-Image', capability: 'image', state: 'missing', size_mb: 12000, tasks: ['image'], suggested: true, fits: true },
    { plugin: IMG, id: 'qwen-edit', label: 'Qwen-Image-Edit', capability: 'image', state: 'missing', size_mb: 20000, tasks: ['edit'], suggested: true, fits: true },
    { plugin: IMG, id: 'ltx', label: 'LTX-2.5', capability: 'image', state: 'missing', size_mb: 30000, tasks: ['video'], suggested: true, fits: true },
    { plugin: IMG, id: 'wan', label: 'Wan 2.2', capability: 'image', state: 'missing', size_mb: 25000, tasks: ['video'], suggested: false, fits: false, why: 'needs 24 GB' },
    { plugin: IMG, id: 'wan-5b', label: 'Wan 5B', capability: 'image', state: 'missing', size_mb: 10000, tasks: ['video'], suggested: false, fits: true },
    { plugin: IMG, id: 'birefnet', label: 'BiRefNet', capability: 'image', state: 'missing', size_mb: 900, tasks: ['cutout'] },
    { plugin: IMG, id: 'moss', label: 'MOSS-Image', capability: 'image', state: 'missing', size_mb: 16000, tasks: ['image'] },
    { plugin: 'tts-serve', id: 'chatterbox', label: 'Chatterbox', capability: 'tts', state: 'missing', size_mb: 6500, suggested: true },
    { plugin: 'tts-serve', id: 'cosy', label: 'CosyVoice', capability: 'tts', state: 'missing', size_mb: 5000 },
    { plugin: 'stt-serve', id: 'whisper', label: 'Whisper', capability: 'stt', state: 'installed', size_mb: 3000 },
];

test('a page lists the models of its purpose by their tasks', () => {
    assert.deepEqual(D.forPurpose(TAGGED, 'video').map(i => i.id), ['ltx', 'wan', 'wan-5b']);
    assert.deepEqual(D.forPurpose(TAGGED, 'image').map(i => i.id), ['z-image', 'moss']);
    assert.deepEqual(D.forPurpose(TAGGED, 'edit').map(i => i.id), ['qwen-edit']);
    assert.deepEqual(D.forPurpose(TAGGED, 'cutout').map(i => i.id), ['birefnet']);
    assert.deepEqual(D.forPurpose(TAGGED, 'layout', ['moss']).map(i => i.id), ['moss']);
    assert.deepEqual(D.forPurpose(TAGGED, 'tts').map(i => i.id), ['chatterbox', 'cosy']);    // speech: by capability
    assert.deepEqual(D.forPurpose(TAGGED, 'stt').map(i => i.id), ['whisper']);
    assert.deepEqual(D.forPurpose(TAGGED, 'nothing'), []);
    assert.deepEqual(D.forPurpose(null, 'video'), []);
});

test('a plugin that tags none of its items shows them all; one that tags shows only the matching ones', () => {
    const untagged = [{ plugin: IMG, id: 'a', capability: 'image', state: 'missing' },
                      { plugin: IMG, id: 'b', capability: 'image', state: 'missing', tasks: [] }];
    assert.deepEqual(D.forPurpose(untagged, 'video').map(i => i.id), ['a', 'b']);
    assert.deepEqual(D.forPurpose(untagged, 'edit').map(i => i.id), ['a', 'b']);
    const mixed = [...untagged, { plugin: IMG, id: 'c', capability: 'image', state: 'missing', tasks: ['video'] }];
    assert.deepEqual(D.forPurpose(mixed, 'video').map(i => i.id), ['c']);
});

test('the checklist ticks the suggested ones that fit, puts them first and adds up the ticked sizes', () => {
    const c = D.checklist(TAGGED, 'video');
    assert.deepEqual(c.rows.map(r => [r.item.id, r.checked]), [['ltx', true], ['wan-5b', false], ['wan', false]]);
    assert.equal(c.rows.find(r => r.item.id === 'wan').fits, false);   // doesn't fit: unticked, marked, last
    assert.equal(c.total_mb, 30000);
    assert.equal(c.count, 1);
    assert.equal(c.unknown, 0);
    assert.equal(c.installed, false);
});

test('untagged, unsuggested items are offered but nothing is ticked', () => {
    const c = D.checklist([{ plugin: IMG, id: 'a', capability: 'image', state: 'missing', size_mb: 100 }], 'video');
    assert.deepEqual(c.rows.map(r => r.checked), [false]);
    assert.equal(c.count, 0);
    assert.equal(c.total_mb, 0);
});

test('the owner\'s own ticks win over the suggestion; a size nobody knows is counted apart', () => {
    const items = [...TAGGED, { plugin: IMG, id: 'mystery', capability: 'image', state: 'missing', tasks: ['video'] }];
    const picks = new Map([[`${IMG}/ltx`, false], [`${IMG}/wan`, true], [`${IMG}/mystery`, true]]);
    const c = D.checklist(items, 'video', { picks });
    assert.deepEqual(c.rows.filter(r => r.checked).map(r => r.item.id).sort(), ['mystery', 'wan']);
    assert.equal(c.total_mb, 25000);
    assert.equal(c.count, 2);
    assert.equal(c.unknown, 1);
});

test('installed and running downloads are shown but not ticked; one installed model ends the missing mode', () => {
    const items = TAGGED.map(i => i.id === 'ltx' ? { ...i, state: 'downloading', done_mb: 100 } : i);
    const c = D.checklist(items, 'video');
    const ltx = c.rows.find(r => r.item.id === 'ltx');
    assert.equal(ltx.checked, false);
    assert.equal(ltx.selectable, false);
    assert.equal(c.count, 0);
    assert.equal(c.installed, false);
    assert.equal(D.checklist(TAGGED, 'stt').installed, true);
});

test('the page stays in the missing mode while it has no model of its purpose and offers some', () => {
    assert.equal(D.needsChoice(D.checklist(TAGGED, 'video'), true), true);
    assert.equal(D.needsChoice(D.checklist(TAGGED, 'video'), false), false);   // the page has a usable model
    assert.equal(D.needsChoice(D.checklist(TAGGED, 'stt'), true), false);      // one is installed (page catches up)
    assert.equal(D.needsChoice(D.checklist([], 'video'), true), false);        // nothing to offer
});

test('the selected models download one after another', () => {
    const items = [{ plugin: 'p', id: 'a', state: 'downloading' }, { plugin: 'p', id: 'b', state: 'missing' },
                   { plugin: 'p', id: 'c', state: 'installed' }, { plugin: 'p', id: 'd', state: 'failed' }];
    assert.deepEqual(D.nextDownload(['p/b', 'p/d'], items), { key: null, queue: ['p/b', 'p/d'] });   // one runs
    const idle = items.map(i => i.id === 'a' ? { ...i, state: 'installed' } : i);
    assert.deepEqual(D.nextDownload(['p/c', 'p/b', 'p/d'], idle), { key: 'p/b', queue: ['p/d'] });   // installed skipped
    assert.deepEqual(D.nextDownload(['p/gone'], idle), { key: null, queue: [] });
    assert.deepEqual(D.nextDownload([], idle), { key: null, queue: [] });
});

test('the plugin to start after an install is the one its manifest names', () => {
    assert.equal(D.startId({ id: 'ai-serve-image', manifest_id: 'comfyui' }, {}), 'comfyui');
    assert.equal(D.startId({ id: 'ai-serve-x' }, { plan: { manifest_id: 'x-serve' } }), 'x-serve');
    assert.equal(D.startId({ id: 'ai-serve-x' }, null), 'ai-serve-x');
});

test('every new text of the checklist has German', async () => {
    const { readFileSync } = await import('node:fs');
    const de = readFileSync(new URL('../static/i18n.de.js', import.meta.url), 'utf8');
    for (const k of D.TEXTS) assert.ok(de.includes(JSON.stringify(k) + ':'), k);
});

test('a page naming its purpose lists only the downloads serving it (no video models on Create images)', () => {
    const items = [
        { plugin: 'comfyui', id: 'z-image-turbo', capability: 'image', tasks: ['image'], state: 'missing' },
        { plugin: 'comfyui', id: 'ltx-2.5-q4', capability: 'image', tasks: ['video', 'text_to_video'], state: 'missing' },
        { plugin: 'comfyui', id: 'wan-2.2', capability: 'image', tasks: ['video', 'image_to_video'], state: 'missing' },
        { plugin: 'comfyui', id: 'ltx-2.5-q3', capability: 'image', tasks: ['video'], state: 'installed' },
        { plugin: 'sd-serve', id: 'iris-turbo', capability: 'image', state: 'missing' },
    ];
    assert.deepEqual(D.missingFor(items, 'image', null, 'image').map(i => i.id), ['z-image-turbo', 'iris-turbo']);
    assert.deepEqual(D.missingFor(items, 'video', null, 'video').map(i => i.id), ['ltx-2.5-q4', 'wan-2.2']);
    // without a purpose: as before, by capability
    assert.deepEqual(D.missingFor(items, 'image').map(i => i.id), ['z-image-turbo', 'ltx-2.5-q4', 'wan-2.2', 'iris-turbo']);
});
