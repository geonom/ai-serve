// Compare models: which models start ticked (owner 2026-12-10: three preselected). The catalog's default model first,
// then the next installed ones in the catalog's order, up to `n`. Pure (tests: node --test tests/cmppick.test.mjs).
const CmpPick = (() => {
    function preselect(catalog, n = 3) {
        const usable = (catalog || []).filter(m => m && m.available);
        const first = usable.filter(m => m.default);
        const rest = usable.filter(m => !m.default);
        return [...first, ...rest].slice(0, n).map(m => m.id);
    }
    return { preselect };
})();

if (typeof module !== 'undefined') module.exports = CmpPick;
