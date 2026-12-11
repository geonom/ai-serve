// "Tools for agents" (Access & API): the tool hub (GET /v1/tools, PUT /api/tools/policy; backend/plugins/tools.py).
// The owner switches each tool off / ask / auto and answers calls waiting for a yes
// (GET/POST /v1/tools/confirmations). Nothing runs just because a plugin offers it.
const TOOL_RISK_TEXT = {
    read: () => tx('looks things up'),
    write: () => tx('changes its own data'),
    external: () => tx('reaches the internet or other services'),
    execute: () => tx('runs code or changes this machine'),
};
const TOOL_MODE_TEXT = { off: () => tx('off'), ask: () => tx('asks first'), auto: () => tx('runs on its own') };

async function fetchTools() {
    const box = document.getElementById('agent-tools');
    if (!box || (box.contains(document.activeElement) && document.activeElement !== document.body)) return;
    let tools, pending;
    try {
        [tools, pending] = await Promise.all([api('/v1/tools'), api('/v1/tools/confirmations')]);
    } catch (err) {
        box.replaceChildren(el('div', { class: 'empty-state', text: tx('Couldn\'t load: {err}', { err: err.message }) }));
        return;
    }
    const rows = [];
    for (const c of pending.data) {
        const args = JSON.stringify(c.arguments, null, 1);
        const answer = async (allow) => {
            try {
                const r = await api(`/v1/tools/confirmations/${encodeURIComponent(c.id)}`, 'POST', { allow });
                addLog(allow ? tx('{tool}: {state}', { tool: c.tool, state: r.state }) : tx('{tool}: declined', { tool: c.tool }),
                       r.state === 'failed' ? 'error' : 'system');
            } catch (err) {
                addLog(tx('Tool: {err}', { err: err.message }), 'error');
            }
            fetchTools();
        };
        rows.push(el('div', { class: 'ms-row tool-ask' },
            el('div', {}, el('strong', { text: tx('{tool} wants to run', { tool: c.tool }) }),
               el('pre', { class: 'muted tool-args', text: args.length > 600 ? args.slice(0, 600) + ' …' : args })),
            el('button', { class: 'btn btn-primary btn-sm', text: tx('Allow once'), onclick: () => answer(true) }),
            el('button', { class: 'btn btn-secondary btn-sm', text: tx('Decline'), onclick: () => answer(false) })));
    }
    for (const t of tools.data) {
        const pick = el('select', { class: 'r-input', 'aria-label': tx('Mode of {tool}', { tool: t.id }) },
            ...['off', 'ask', 'auto'].filter(m => !(t.always_ask && m === 'auto'))
                .map(m => el('option', { value: m, text: TOOL_MODE_TEXT[m](), selected: m === t.mode })));
        pick.addEventListener('change', async () => {
            try {
                await api('/api/tools/policy', 'PUT', { tools: { [t.id]: pick.value } });
                addLog(tx('{tool}: {mode}', { tool: t.id, mode: TOOL_MODE_TEXT[pick.value]() }), 'system');
            } catch (err) {
                addLog(tx('Tool: {err}', { err: err.message }), 'error');
            }
            pick.blur();
            fetchTools();
        });
        const risk = (TOOL_RISK_TEXT[t.risk] || TOOL_RISK_TEXT.execute)();
        rows.push(el('div', { class: 'ms-row' },
            el('div', {}, el('strong', { text: t.label || t.id }),
               el('span', { class: 'muted', text: `  ${t.provider} · ${risk}${t.always_ask ? ' · ' + tx('always asks first') : ''}${t.available ? '' : ' · ' + tx('not reachable')}` }),
               t.description ? el('div', { class: 'muted', text: t.description }) : ''),
            pick));
    }
    if (!tools.data.length) rows.push(el('div', { class: 'empty-state', text: tx('No plugin offers tools yet (capability "tools").') }));
    if (tools.errors && tools.errors.length) rows.push(el('div', { class: 'muted', text: tools.errors.join(' · ') }));
    box.replaceChildren(...rows);
}

document.addEventListener('DOMContentLoaded', () => {
    fetchTools();
    setInterval(() => { if (document.getElementById('api-doc-tab')?.classList.contains('active')) fetchTools(); }, 5000);
});
