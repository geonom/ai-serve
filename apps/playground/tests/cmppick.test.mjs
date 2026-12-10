// node --test tests/cmppick.test.mjs -- which models Compare models starts with (static/cmppick.js)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const P = createRequire(import.meta.url)('../static/cmppick.js');
const row = (id, available = true, def = false) => ({ id, available, default: def });

test('three preselected: the default model first, then the next installed ones in order', () => {
    const cat = [row('a'), row('b', false), row('c'), row('d', true, true), row('e'), row('f')];
    assert.deepEqual(P.preselect(cat), ['d', 'a', 'c']);
});

test('without a default the first three installed; fewer when fewer are installed', () => {
    assert.deepEqual(P.preselect([row('a'), row('b'), row('c'), row('d')]), ['a', 'b', 'c']);
    assert.deepEqual(P.preselect([row('a', false), row('b')]), ['b']);
    assert.deepEqual(P.preselect([]), []);
    assert.deepEqual(P.preselect(null), []);
});
