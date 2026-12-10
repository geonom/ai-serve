// node --test tests/nav.test.mjs -- the header's areas and the second row of pages (static/nav.js)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';

const req = createRequire(import.meta.url);
const N = req('../static/nav.js');

// the pages as index.html lists them (data-tab + data-area of every .tab-link)
const html = readFileSync(new URL('../static/index.html', import.meta.url), 'utf8');
const PAGES = [...html.matchAll(/<button class="tab-link[^"]*"[^>]*data-tab="([^"]+)"(?:[^>]*data-area="([^"]+)")?/g)]
    .map(m => ({ tab: m[1], area: m[2] || null }));

test('Overview plus four areas; every page keeps its tab id', () => {
    assert.deepEqual(PAGES.map(p => p.tab).sort(),
        ['compare', 'docs', 'gateway', 'image-gen', 'layout', 'mine', 'overview', 'speech', 'texts', 'video']);
    assert.deepEqual([...new Set(PAGES.map(p => p.area))], ['overview', 'video', 'speech', 'text', 'image']);
    const areas = [...html.matchAll(/class="[^"]*sw-area[^"]*"[^>]*data-area="([^"]+)"/g)].map(m => m[1]);
    assert.deepEqual(areas, ['overview', 'text', 'image', 'video', 'speech']);
});

test('the pages of an area, and which one it opens', () => {
    assert.deepEqual(N.pagesOf(PAGES, 'text'), ['gateway', 'texts', 'docs']);
    assert.deepEqual(N.pagesOf(PAGES, 'image'), ['image-gen', 'layout', 'compare', 'mine']);
    assert.equal(N.opens(PAGES, 'image'), 'image-gen');
    assert.equal(N.opens(PAGES, 'image', 'mine'), 'mine');
    assert.equal(N.opens(PAGES, 'image', 'docs'), 'image-gen');   // a page of another area doesn't count
});

test('the second row only for an area with several pages', () => {
    assert.equal(N.subrow(PAGES, 'compare'), 'image');
    assert.equal(N.subrow(PAGES, 'texts'), 'text');
    assert.equal(N.subrow(PAGES, 'video'), null);
    assert.equal(N.subrow(PAGES, 'overview'), null);
    assert.equal(N.subrow(PAGES, 'extra'), null);   // a page outside the areas (an installation's own) lights up none
    assert.equal(N.areaOf(PAGES, 'extra'), null);
});
