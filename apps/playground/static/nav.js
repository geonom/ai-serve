// Navigation (owner 2026-12-10): one header row with Overview and four areas -- Text, Images, Video, Speech; the
// chosen area's pages appear as a second row, only for that area and only when it has more than one page. Every
// page keeps its button .tab-link[data-tab] (app.js switches pages, help.js and the tests find them); a one-page area
// is its own tab-link. A page outside the areas (an installation's own addition) lights up no area.
// Pure part first (tests: node --test tests/nav.test.mjs).

const NavRules = (() => {
    // which area a page belongs to; `pages` = [{tab, area}] as the markup lists them
    function areaOf(pages, tab) {
        const p = (pages || []).find(x => x.tab === tab);
        return p ? p.area || null : null;
    }
    // the pages of an area, in the markup's order
    function pagesOf(pages, area) {
        return (pages || []).filter(x => x.area === area).map(x => x.tab);
    }
    // the page an area opens: the one last open in it, else its first
    function opens(pages, area, last) {
        const own = pagesOf(pages, area);
        return last && own.includes(last) ? last : own[0] || null;
    }
    // the second row shows the area of the open page, when it has more than one page
    function subrow(pages, tab) {
        const area = areaOf(pages, tab);
        return area && pagesOf(pages, area).length > 1 ? area : null;
    }
    return { areaOf, pagesOf, opens, subrow };
})();

if (typeof module !== 'undefined') module.exports = NavRules;

(function nav() {
    if (typeof document === 'undefined') return;
    const links = () => [...document.querySelectorAll('.tab-link[data-tab]')];
    const pages = () => links().map(l => ({ tab: l.dataset.tab, area: l.dataset.area || null }));
    const last = {};   // area -> the page last open in it

    function show(tab) {
        const list = pages();
        const area = NavRules.areaOf(list, tab);
        if (area) last[area] = tab;
        const row = NavRules.subrow(list, tab);
        document.querySelectorAll('.sw-areas .sw-area').forEach(b => {
            const on = b.dataset.area === area;
            b.classList.toggle('active', on);
            if (!b.classList.contains('tab-link')) b.setAttribute('aria-expanded', String(on));
        });
        document.querySelectorAll('.sw-subnav-group').forEach(g => { g.hidden = g.dataset.area !== row; });
        const sub = document.querySelector('.sw-subnav');
        if (sub) sub.hidden = !row;
    }

    // an area without a page of its own (Text, Images) opens its last or first page
    document.querySelectorAll('.sw-areas .sw-area:not(.tab-link)').forEach(b => b.addEventListener('click', () => {
        const tab = NavRules.opens(pages(), b.dataset.area, last[b.dataset.area]);
        const link = tab && document.querySelector(`.tab-link[data-tab="${tab}"]`);
        if (link) link.click();
    }));
    links().forEach(l => l.addEventListener('click', () => show(l.dataset.tab)));
    show((document.querySelector('.tab-link.active') || {}).dataset?.tab || 'overview');
})();
