// Missing models and engines (owner, 2026-10-22): a page shows what it could use but isn't installed, with its size
// and -- for the owner -- a "Download" button and progress; others are told to ask the owner. When a whole ability is
// missing (no plugin offers it), the page says so plainly instead of showing an empty list. The gateway lists what
// plugins can download (GET /api/plugins/installs) and starts one (POST /api/plugins/{plugin}/install {"id"}); the
// Playground forwards the start only for its owner. Pure part first (tests: node --test tests/downloads.test.mjs).

const DownloadRules = (() => {
    // what a page can still download: items of its capability that aren't installed (`only`: just these item ids)
    function missing(items, capability, only = null) {
        return (items || []).filter(i => (!capability || i.capability === capability) && i.state !== 'installed'
            && (!only || only.includes(i.id)));
    }
    function sizeText(mb) {
        if (mb === null || mb === undefined) return '';
        return mb >= 1024 ? `~${(mb / 1024).toLocaleString(I18N.locale, { maximumFractionDigits: 1 })} GB` : `~${mb} MB`;
    }
    function stateText(i) {
        if (i.state === 'downloading') {
            return i.done_mb !== null && i.done_mb !== undefined && i.size_mb
                ? tx('Downloading … {done} of {total}', { done: sizeText(i.done_mb).replace('~', ''), total: sizeText(i.size_mb).replace('~', '') })
                : tx('Downloading and setting up … this can take a while');
        }
        if (i.state === 'failed') return tx('Failed: {err}', { err: i.error || '?' });
        return '';
    }
    // plugins of a capability that aren't running (so their downloads can't be listed) -- offered to start
    function downFor(down, capability) {
        return capability ? (down || []).filter(d => d.capability === capability) : [];
    }
    // The plugins a page may suggest when its ability is missing (ai-serve's step B4, 2026-12-03). Fixed here on
    // purpose; the Playground's server installs nothing else (playground/policy.py INSTALLABLE).
    const PAGE_PLUGINS = {
        image: ['ai-serve-sd', 'ai-serve-image'],          // create images, compare
        'image-edit': ['ai-serve-image'],                  // edit, style, layout
        video: ['ai-serve-image'],
        tts: ['ai-serve-piper', 'ai-serve-tts'],
        stt: ['ai-serve-stt'],
    };
    // which of a page's plugins to suggest: only when the ability is missing -- the page says so (`hinted`) or no
    // plugin at all provides the capability (`present`: also plugins added by URL count) -- and only uninstalled ones
    function suggest(available, present, capability, plugins, hinted) {
        if (!plugins || !plugins.length) return [];
        const missingAbility = hinted || (capability && !(present || []).includes(capability));
        if (!missingAbility) return [];
        const byId = new Map((available || []).map(p => [p.id, p]));
        return plugins.map(id => byId.get(id)).filter(p => p && p.state !== 'installed');
    }
    return { missing, sizeText, stateText, downFor, suggest, PAGE_PLUGINS };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = DownloadRules;

const Downloads = (() => {
    if (typeof document === 'undefined') return null;
    let items = [], down = [], isOwner = false, loading = null, poll = null;
    let available = [], present = [], atHome = false;   // plugins to suggest (B4); at home = may install them
    const installs = new Map();        // plugin id -> its install job (POST /api/plugins/add)
    let installPoll = null;
    const starting = new Set();
    const panels = new Map();          // element -> {capability, hint, only, plugins}
    const since = new Map();           // download / install started from this page -> when (for "running for 1:23")

    // a bar (when the whole is known) and the time since this page started it -- the same look as progress.js
    function progressRow(fraction, key) {
        const box = el('div', 'pg-wait');
        if (fraction !== null && fraction !== undefined) {
            const bar = el('div', 'pg-wait-bar'), fill = el('div', 'pg-wait-fill');
            fill.style.width = `${Math.round(Math.min(1, fraction) * 1000) / 10}%`;
            bar.append(fill);
            box.append(bar);
        }
        if (since.has(key)) box.append(el('div', 'pg-wait-time', WaitRules.runningFor((Date.now() - since.get(key)) / 1000)));
        return box.childNodes.length ? box : null;
    }

    const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

    async function refresh() {
        try {
            const [list, me, avail] = await Promise.all([api('/api/plugins/installs'),
                swFetch('/sw/me').then(r => r.ok ? r.json() : {}).catch(() => ({})),
                api('/api/plugins/available').catch(() => ({}))]);
            available = avail.plugins || [];
            present = avail.capabilities_present || [];
            atHome = !!me.at_home;
            const before = new Map(items.map(i => [`${i.plugin}/${i.id}`, i.state]));
            items = list.items || [];
            down = list.down || [];
            isOwner = !!me.is_owner;
            for (const i of items) {
                if (before.get(`${i.plugin}/${i.id}`) === 'downloading' && i.state === 'installed') {
                    addLog(tx('{label} is installed.', { label: i.label }), 'success');
                    if (typeof showToast === 'function') showToast(tx('{label} is installed.', { label: i.label }), 'success');
                    window.dispatchEvent(new CustomEvent('sw-installed', { detail: { capability: i.capability } }));
                } else if (before.get(`${i.plugin}/${i.id}`) === 'downloading' && i.state === 'failed') {
                    addLog(tx('{label}: download failed: {err}', { label: i.label, err: i.error || '?' }), 'error');
                }
            }
        } catch (err) {
            items = [];
            down = [];
        }
        renderAll();
        clearTimeout(poll);
        if (items.some(i => i.state === 'downloading')) poll = setTimeout(refresh, 3000);
    }

    function ready() {
        if (!loading) loading = refresh();
        return loading;
    }

    async function start(i, btn) {
        btn.disabled = true;
        try {
            await api(`/api/plugins/${encodeURIComponent(i.plugin)}/install`, 'POST', { id: i.id });
            since.set(`item:${i.plugin}/${i.id}`, Date.now());
            addLog(tx('{label}: download started ({size}).', { label: i.label, size: DownloadRules.sizeText(i.size_mb) || '?' }), 'system');
        } catch (err) {
            addLog(tx('{label}: download not started: {err}', { label: i.label, err: err.message }), 'error');
        }
        refresh();
    }

    // --- installing a plugin a page needs (B4): its plan, then setup.sh only after "Run setup" -------------------
    async function install(p, btn) {
        btn.disabled = true;
        try {
            const job = await api('/api/plugins/add', 'POST', { id: p.id });
            installs.set(p.id, job);
            since.set(`plugin:${p.id}`, Date.now());
            addLog(tx('{name}: cloning …', { name: p.name }), 'system');
        } catch (err) {
            addLog(tx('{name}: not installed: {err}', { name: p.name, err: err.message }), 'error');
        }
        followInstalls();
    }

    async function installAction(p, action, btn) {
        const job = installs.get(p.id);
        if (!job) return;
        btn.disabled = true;
        try {
            installs.set(p.id, await api(`/api/plugins/add/${encodeURIComponent(job.id)}/${action}`, 'POST', {}));
            if (action === 'confirm') since.set(`plugin:${p.id}`, Date.now());   // the setup's own time
        } catch (err) {
            addLog(tx('{name}: {err}', { name: p.name, err: err.message }), 'error');
        }
        followInstalls();
    }

    async function followInstalls() {
        clearTimeout(installPoll);
        let running = false;
        for (const [pid, job] of installs) {
            if (['done', 'failed', 'declined', 'cancelled'].includes(job.state)) continue;
            try {
                const now = await api(`/api/plugins/add/${encodeURIComponent(job.id)}`);
                installs.set(pid, now);
                if (now.state === 'done') {
                    const p = available.find(a => a.id === pid) || { name: pid, capabilities: [] };
                    addLog(tx('{name} is installed.', { name: p.name }), 'success');
                    if (typeof showToast === 'function') showToast(tx('{name} is installed.', { name: p.name }), 'success');
                    for (const c of p.capabilities || []) window.dispatchEvent(new CustomEvent('sw-installed', { detail: { capability: c } }));
                    loading = null;
                    refresh();
                }
                running = running || !['done', 'failed', 'declined', 'cancelled'].includes(now.state);
            } catch (err) { /* shown on the next round */ running = true; }
        }
        renderAll();
        if (running) installPoll = setTimeout(followInstalls, 2000);
    }

    function installRow(p) {
        const row = el('div', 'dl-row');
        const text = el('div', 'dl-text');
        text.append(el('strong', null, p.name), el('span', 'muted small', ' ' + [p.size_gb != null ? `~${p.size_gb} GB` : '', p.license].filter(Boolean).join(' · ')));
        if (p.description) text.append(el('div', 'muted small', p.description));
        row.append(text);
        const job = installs.get(p.id);
        if (job) {
            const plan = job.plan || {};
            const say = {
                cloning: tx('Cloning and checking …'),
                awaiting_confirmation: tx('Ready to set up -- please check:'),
                setting_up: tx('Setting up … this can take a while'),
                done: tx('Installed.'),
                failed: tx('Failed: {err}', { err: job.error || '?' }),
                declined: tx('Not set up.'), cancelled: tx('Stopped.'),
            }[job.state] || job.state;
            text.append(el('div', 'small dl-state', say));
            if (job.state === 'awaiting_confirmation') {
                for (const [k, v] of [[tx('From'), plan.repo], [tx('Will run'), plan.setup ? plan.setup.command.join(' ') : '']]) {
                    if (v) { const d = el('div', 'small'); d.append(el('span', 'muted', `${k}: `), el('code', null, v)); text.append(d); }
                }
                text.append(el('div', 'small dl-warn', tx('setup.sh comes from this repository and runs with your rights. Nothing of it ran yet.')));
                const yes = el('button', 'btn btn-primary btn-sm', tx('Run setup'));
                yes.type = 'button';
                yes.addEventListener('click', () => installAction(p, 'confirm', yes));
                const no = el('button', 'btn btn-secondary btn-sm', tx('Not now'));
                no.type = 'button';
                no.addEventListener('click', () => installAction(p, 'decline', no));
                row.append(yes, no);
            } else if (job.state === 'setting_up' || job.state === 'cloning') {
                const prog = progressRow(null, `plugin:${p.id}`);
                if (prog) text.append(prog);
            }
            if (job.state === 'setting_up') {
                if (job.output && job.output.length) text.append(el('div', 'muted small', job.output[job.output.length - 1]));
                const stop = el('button', 'btn btn-secondary btn-sm', tx('Stop'));
                stop.type = 'button';
                stop.addEventListener('click', () => installAction(p, 'cancel', stop));
                row.append(stop);
            }
            return row;
        }
        if (p.state === 'missing' && isOwner && atHome) {
            const btn = el('button', 'btn btn-secondary btn-sm', tx('Install {name}', { name: p.name }));
            btn.type = 'button';
            btn.addEventListener('click', () => install(p, btn));
            row.append(btn);
        } else {
            row.append(el('span', 'muted small', p.state === 'unpublished' ? tx('Not available yet.')
                : p.state === 'unsupported' ? tx('Not for this system.')
                : isOwner ? tx('Not installed – it can be installed at home (on this machine or your own devices).')
                : tx('Not installed – the owner can install it.')));
        }
        return row;
    }

    async function startPlugin(d, btn, note) {
        btn.disabled = true;
        starting.add(d.plugin);
        const wait = Waiting.start(note, { label: tx('Starting {name} … the first start can take a few minutes.', { name: d.plugin_name }),
                                           capability: d.capability });
        try {
            await api(`/api/plugins/${encodeURIComponent(d.plugin)}/start`, 'POST', {}, { wait });
            addLog(tx('{name} is running.', { name: d.plugin_name }), 'success');
            // its models and downloads are there now: pages of that capability load their lists again
            window.dispatchEvent(new CustomEvent('sw-installed', { detail: { capability: d.capability } }));
        } catch (err) {
            addLog(tx('{name} didn\'t start: {err}', { name: d.plugin_name, err: err.message }), 'error');
        }
        wait.stop();
        starting.delete(d.plugin);
        loading = null;
        await refresh();
    }

    function render(box, { capability, hint, only, plugins }) {
        const missing = capability === false ? [] : DownloadRules.missing(items, capability, only);
        const stopped = DownloadRules.downFor(down, capability);
        const suggested = DownloadRules.suggest(available, present, capability, plugins, !!hint);
        box.replaceChildren();
        if (hint) {   // a string, or {text, href, link}: the text plus a link to how to get it
            const h = el('div', 'dl-hint', typeof hint === 'string' ? hint : hint.text);
            if (hint.href) {
                const a = el('a', null, hint.link || hint.href);
                a.href = hint.href; a.target = '_blank'; a.rel = 'noopener';
                h.append(' ', a);
            }
            box.append(h);
        }
        for (const p of suggested) box.append(installRow(p));
        for (const i of missing) {
            const row = el('div', 'dl-row' + (i.state === 'failed' ? ' failed' : ''));
            const text = el('div', 'dl-text');
            text.append(el('strong', null, i.label), el('span', 'muted small', ' ' + [DownloadRules.sizeText(i.size_mb), i.license].filter(Boolean).join(' · ')));
            if (i.description) text.append(el('div', 'muted small', tx(i.description)));
            const state = DownloadRules.stateText(i);
            if (state) text.append(el('div', 'small dl-state', state));
            if (i.state === 'downloading') {
                const prog = progressRow(i.done_mb != null && i.size_mb ? i.done_mb / i.size_mb : null, `item:${i.plugin}/${i.id}`);
                if (prog) text.append(prog);
            }
            row.append(text);
            if (i.state !== 'downloading') {
                if (isOwner) {
                    const btn = el('button', 'btn btn-secondary btn-sm', i.state === 'failed' ? tx('Try again') : tx('Download'));
                    btn.type = 'button';
                    btn.addEventListener('click', () => start(i, btn));
                    row.append(btn);
                } else {
                    row.append(el('span', 'muted small', tx('Not installed – the owner can download it.')));
                }
            }
            box.append(row);
        }
        for (const d of stopped) {   // a plugin that isn't running: say why, and let the owner start it
            const row = el('div', 'dl-row');
            const text = el('div', 'dl-text');
            text.append(el('strong', null, d.plugin_name),
                        el('div', 'muted small', tx('isn\'t running: {reason}', { reason: d.reason || '?' })));
            const note = el('div', 'small dl-state', starting.has(d.plugin)
                ? tx('Starting {name} … the first start can take a few minutes.', { name: d.plugin_name }) : '');
            text.append(note);
            row.append(text);
            if (isOwner) {
                const btn = el('button', 'btn btn-secondary btn-sm', tx('Start {name}', { name: d.plugin_name }));
                btn.type = 'button';
                btn.disabled = starting.has(d.plugin);
                btn.addEventListener('click', () => startPlugin(d, btn, note));
                row.append(btn);
            } else {
                row.append(el('span', 'muted small', tx('The owner can start it.')));
            }
            box.append(row);
        }
        box.hidden = !hint && !missing.length && !stopped.length && !suggested.length;
    }

    function renderAll() {
        for (const [box, opts] of panels) if (box.isConnected) render(box, opts);
    }

    // Show what `capability` could still download in `box`; `hint` (optional) explains a missing ability;
    // `only` (optional) narrows the offer to these item ids.
    // `plugins` (optional): the plugins this page suggests when its ability is missing (DownloadRules.PAGE_PLUGINS)
    function panel(box, capability, hint = '', only = null, plugins = null) {
        if (!box) return;
        panels.set(box, { capability, hint, only, plugins });
        ready().then(() => render(box, { capability, hint, only, plugins }));
    }

    return { panel, ready, refresh, items: () => items, down: () => down, isOwner: () => isOwner };
})();
