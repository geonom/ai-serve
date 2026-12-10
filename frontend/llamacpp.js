// "llama.cpp versions" on Compute & models (GET /api/llamacpp; backend/routers/llamacpp.py). Owner 2026-12-10:
// several versions side by side -- the default marked, another made default or added by its folder, the newer
// release as a hint with Install, and the table: which model runs with which version (✓ / ✗ with the error line on
// hover / –), its speed from real runs, a Probe per cell, and a per-model choice at the model's name.
let llamacppAt = 0;
let llamacppData = null;
let lcOpen = null;          // the model whose version choice is open (inline, at its word)
let lcMoreOpen = false;     // the found folders and the folder field, folded

const LC_REASON = {
    default: 'default', pinned: 'your choice', 'known-good': 'the default can\'t run it',
    'newest-untried': 'the default can\'t run it -- trying the newest', 'default-anyway': 'no version is known to run it',
};

function lcSource(r) {
    return { setting: tx('the setting (LLAMA_SERVER_BIN)'), release: tx('prebuilt release'), build: tx('own build') }[r.source] || r.source;
}

async function lcAct(path, method, body, okText) {
    lcOpen = null;
    if (document.activeElement && document.activeElement.blur) document.activeElement.blur();   // the card may be redrawn
    try {
        await api(path, method, body);
        if (okText) addLog(okText, 'system');
    } catch (err) {
        addLog(`llama.cpp: ${err.message}`, 'error');
    }
    fetchLlamacpp(true);
}

function lcFmt(n) {
    return n === null || n === undefined ? '' : (n >= 100 ? Math.round(n) : n.toFixed(1));
}

function lcCell(m, r, cell) {
    const c = cell || {};
    const speeds = Object.entries(c.speeds || {});
    const probe = c.probe;
    const lines = [];
    let mark = '–', tone = 'muted';
    if (c.load === 'ok') { mark = '✓'; tone = 'tone-ok'; }
    if (c.load === 'unsupported') { mark = '✗'; tone = 'tone-warn'; lines.push(c.error || tx('this version can\'t run it')); }
    for (const [card, s] of speeds) {
        lines.push(tx('{card}: generation {gen} t/s, prompt {prompt} t/s ({n} runs)',
                      { card, gen: lcFmt(s.gen) || '?', prompt: lcFmt(s.prompt) || '?', n: s.runs }));
    }
    if (probe) {
        if (probe.loaded === false) lines.push(tx('Probe: did not load -- {err}', { err: probe.error || '?' }));
        else if (probe.note) lines.push(tx('Probe: loads'));
        else {
            lines.push(tx('Probe: capital of Bulgaria {ok} ({answer})', { ok: probe.passed ? '✓' : '✗', answer: probe.answer || '' }));
            if (probe.gen_tps) lines.push(tx('Probe: generation {gen} t/s on {card}', { gen: lcFmt(probe.gen_tps), card: probe.card || '' }));
            if (probe.vision !== undefined && probe.vision !== null) lines.push(tx('Probe: picture {ok} ({answer})', { ok: probe.vision ? '✓' : '✗', answer: probe.vision_answer || '' }));
        }
        if (probe.loaded && (probe.passed === false || probe.vision === false)) tone = 'tone-warn';
    }
    const gens = speeds.map(([, s]) => s.gen).filter(x => x);
    const best = gens.length ? Math.max(...gens) : (probe && probe.gen_tps) || null;
    const running = llamacppData.probe && !['done', 'failed'].includes(llamacppData.probe.state);
    const here = running && llamacppData.probe.model === m.name && llamacppData.probe.runtime === r.id;
    return el('td', { class: 'lc-cell', title: lines.join('\n') || null },
        el('span', { class: tone, text: here ? tx('probing …') : mark }),
        best ? el('span', { class: 'muted small', text: ` ${lcFmt(best)} t/s` }) : null,
        r.available && !running ? el('button', {
            class: 'link-btn lc-probe', text: tx('Probe'),
            title: tx('Loads {model} with {version}, asks the capital of Bulgaria, ~100 words of prose and a picture question (when it sees), then unloads it', { model: m.name, version: r.label }),
            onclick: () => lcAct('/api/llamacpp/probe', 'POST', { model: m.name, runtime: r.id },
                                 tx('Probe of {model} with {version} started', { model: m.name, version: r.label })),
        }) : null);
}

function lcChoice(m, rts) {
    // the choice is a word; a click opens the versions right there (owner's rule: menus at the word, no select per row)
    const auto = rts.find(r => r.id === (m.choice && !m.pin ? m.choice.runtime : null));
    const pinned = m.pin ? rts.find(r => r.id === m.pin) : null;
    const word = m.pin ? (pinned ? pinned.label : m.pin) : tx('automatic · {v}', { v: auto ? auto.label : '?' });
    const why = m.choice && !m.pin && m.choice.reason !== 'default' ? tx(LC_REASON[m.choice.reason] || m.choice.reason) : '';
    if (lcOpen !== m.name) {
        return el('td', {}, el('button', { class: 'link-btn', text: word,
            'aria-label': tx('llama.cpp version for {model}: {v}', { model: m.name, v: word }),
            onclick: () => { lcOpen = m.name; renderLlamacpp(true); } }),
            why ? el('div', { class: 'muted small', text: why }) : null);
    }
    const pick = (rid) => lcAct('/api/llamacpp/pins', 'PUT', { model: m.name, runtime: rid },
        rid ? tx('{model}: always with {version}', { model: m.name, version: rid })
            : tx('{model}: version chosen automatically again', { model: m.name }));
    const opts = [el('button', { class: 'link-btn' + (m.pin ? '' : ' lc-on'), text: tx('automatic'), onclick: () => pick(null) }),
                  ...rts.map(r => el('button', { class: 'link-btn' + (m.pin === r.id ? ' lc-on' : ''), text: r.label, title: r.path,
                                                 onclick: () => pick(r.id) })),
                  el('button', { class: 'link-btn muted', text: '×', 'aria-label': tx('close'),
                                 onclick: () => { lcOpen = null; renderLlamacpp(true); } })];
    return el('td', { class: 'lc-opts' }, ...opts);
}

function lcVersions(d) {
    const rows = d.runtimes.map(r => el('div', { class: 'ms-row' },
        el('div', {}, el('strong', { text: r.label }),
           el('span', { class: 'muted small', text: `  ${lcSource(r)} · ${r.backend}${r.available ? '' : ` · ${tx('not found')}`}` }),
           el('div', { class: 'muted small mono', text: r.path })),
        r.default ? el('span', { class: 'tag', text: tx('default') })
                  : el('button', { class: 'link-btn', text: tx('Make default'),
                                   title: tx('Every model loads with this version unless you chose another for it'),
                                   onclick: () => lcAct('/api/llamacpp/default', 'PUT', { runtime: r.id }, tx('{v} is the default now', { v: r.label })) }),
        r.default ? null : el('button', { class: 'link-btn', text: tx('Remove from list'),
                                         title: tx('ai-serve stops using it; its files stay where they are'),
                                         onclick: () => lcAct(`/api/llamacpp/runtimes/${encodeURIComponent(r.id)}`, 'DELETE', null, tx('{v} removed from the list (files kept)', { v: r.label })) })));
    for (const p of d.problems || []) rows.push(el('div', { class: 'muted small', text: `${p.folder}: ${p.error}` }));
    const rel = d.release || {};
    const job = d.install;
    if (job && job.state === 'running') {
        const pct = job.total ? Math.floor(100 * job.done / job.total) : 0;
        rows.push(el('div', { class: 'ms-row muted', text: tx('Installing {label} … {pct} %', { label: job.label || 'llama.cpp', pct }) }));
    } else if (job && job.state === 'failed') {
        rows.push(el('div', { class: 'ms-row tone-warn', text: tx('Install failed: {err}', { err: job.error || '?' }) }));
    } else if (job && job.state === 'done') {
        rows.push(el('div', { class: 'ms-row tone-ok', text: tx('Installed -- it is in the list; make it the default or let models use it') }));
    }
    if (rel.newer && !(job && job.state === 'running')) {
        rows.push(el('div', { class: 'ms-row' },
            el('div', {}, el('span', { text: tx('llama.cpp {tag} is out', { tag: rel.tag }) }),
               el('span', { class: 'muted small', text: rel.newest_installed ? `  ${tx('newest here: b{b}', { b: rel.newest_installed })}` : '' })),
            el('button', { class: 'btn btn-secondary btn-sm', text: tx('Install'),
                           title: tx('Downloads the prebuilt release that fits this machine from GitHub (checked against GitHub\'s checksum) into runtimes/. It doesn\'t become the default by itself.'),
                           onclick: () => lcAct('/api/llamacpp/install', 'POST', null, tx('Installing llama.cpp {tag}', { tag: rel.tag })) })));
    }
    const more = [];
    for (const s of d.suggestions || []) {
        more.push(el('div', { class: 'ms-row' },
            el('div', {}, el('span', { class: 'muted', text: tx('Found: ') }), el('span', { class: 'mono small', text: s.folder })),
            el('button', { class: 'btn btn-secondary btn-sm', text: tx('Add'),
                           onclick: () => lcAct('/api/llamacpp/runtimes', 'POST', { folder: s.folder }, tx('{name} added', { name: s.name })) })));
    }
    const folder = el('input', { class: 'r-input', placeholder: tx('Folder, e.g. /home/me/llama.cpp-b13004'), 'aria-label': tx('Folder of a llama.cpp build'), 'data-key': 'lc-folder' });
    more.push(el('div', { class: 'ms-row' }, el('span', { class: 'muted', text: tx('Another build (its llama-server in build/bin/):') }), folder,
        el('button', { class: 'btn btn-secondary btn-sm', text: tx('Add folder'),
                       onclick: () => folder.value.trim() && lcAct('/api/llamacpp/runtimes', 'POST', { folder: folder.value.trim() }, tx('{name} added', { name: folder.value.trim() })) })));
    const n = (d.suggestions || []).length;
    const fold = el('details', { class: 'lc-more' }, el('summary', { class: 'muted small',
        text: n ? tx('{n} more llama.cpp folders found here -- add one', { n }) : tx('Add a version by its folder') }), ...more);
    fold.open = lcMoreOpen;
    fold.addEventListener('toggle', () => { lcMoreOpen = fold.open; });
    rows.push(fold);
    return rows;
}

function lcProbeLine(p) {
    if (!p) return null;
    const what = `${p.model} · ${p.runtime}`;
    if (!['done', 'failed'].includes(p.state)) return el('p', { class: 'muted small', text: tx('Probe running: {what} ({state})', { what, state: tx(p.state) }) });
    const r = p.result || {};
    if (p.state === 'failed') return el('p', { class: 'small tone-warn', text: tx('Probe {what}: {err}', { what, err: p.error || '?' }) });
    const bits = [r.note ? tx('loads') : tx('capital of Bulgaria {ok}', { ok: r.passed ? '✓' : '✗' })];
    if (r.gen_tps) bits.push(`${lcFmt(r.gen_tps)} t/s`);
    if (r.vision !== undefined && r.vision !== null) bits.push(tx('picture {ok}', { ok: r.vision ? '✓' : '✗' }));
    return el('p', { class: 'muted small', text: tx('Probe {what}: {result}', { what, result: bits.join(' · ') }) });
}

function lcBusy(d) {
    return !!d && ((d.probe && !['done', 'failed'].includes(d.probe.state)) || (d.install && d.install.state === 'running'));
}

// Asked every 10 s with the page (every 4 s while a probe or an install runs); never rebuilt while the owner works in it.
async function fetchLlamacpp(force = false) {
    const box = document.getElementById('llamacpp');
    if (!box || (!force && Date.now() - llamacppAt < (lcBusy(llamacppData) ? 4000 : 10000))) return;
    if (box.contains(document.activeElement) && document.activeElement !== document.body) return;
    llamacppAt = Date.now();
    try {
        llamacppData = await api('/api/llamacpp');
    } catch (err) {
        box.replaceChildren(el('div', { class: 'empty-state', text: tx('Couldn\'t load: {err}', { err: err.message }) }));
        return;
    }
    renderLlamacpp();
}

function renderLlamacpp(own = false) {
    const box = document.getElementById('llamacpp');
    const d = llamacppData;
    if (!box || !d || (!own && box.contains(document.activeElement) && document.activeElement !== document.body)) return;
    const rts = d.runtimes || [];
    const q = (document.getElementById('compute-model-search')?.value || '').trim().toLowerCase();
    const all = d.models || [];
    // without a search only what there is something to say about: a result, your choice, or another version than the
    // default; every other model through the search (and its Probe there)
    const known = m => m.pin || Object.keys(m.cells || {}).length || (m.choice && m.choice.reason !== 'default');
    const models = q ? all.filter(m => m.name.toLowerCase().includes(q)) : all.filter(known);
    const shown = models.slice(0, 200);
    const untried = q ? 0 : all.length - models.length;
    const table = el('table', { class: 'r-table lc-table' },
        el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: tx('Model') }), el('th', { scope: 'col', text: tx('Version') }),
            ...rts.map(r => el('th', { scope: 'col', class: 'lc-col', title: r.path, text: r.label + (r.default ? ' ★' : '') })))),
        el('tbody', {}, ...shown.map(m => el('tr', {},
            el('td', { class: 'mono small', text: m.name }),
            lcChoice(m, rts),
            ...rts.map(r => lcCell(m, r, m.cells[r.id]))))));
    const typed = box.querySelector('input[data-key="lc-folder"]')?.value || '';
    box.replaceChildren(...lcVersions(d), lcProbeLine(d.probe) || '',
        el('div', { class: 'table-scroll' }, table),
        untried ? el('p', { class: 'muted small', text: tx('{n} more models not tried with any version yet -- find one through the search above to probe it.', { n: untried }) }) : '',
        models.length > shown.length ? el('p', { class: 'muted small', text: tx('{n} more -- find them through the search.', { n: models.length - shown.length }) }) : '');
    const fresh = box.querySelector('input[data-key="lc-folder"]');
    if (fresh && typed) fresh.value = typed;
}

document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('compute-model-search')?.addEventListener('input', () => renderLlamacpp(true));
});
