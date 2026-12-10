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
    // the same for a page that names its purpose (DownloadRules.PURPOSES): only the items serving it -- Create images
    // listed the image plugin's video models before (they share its capability), the video page none of them
    function missingFor(items, capability, only = null, purpose = null) {
        const plain = missing(items, capability, only);
        if (!purpose || !PURPOSES[purpose] || !PURPOSES[purpose].tasks) return plain;
        // tagged items by their tasks; an untagged one (a plugin that tags nothing) by the page's own capability
        const serving = new Set(forPurpose(items, purpose, only).filter(tagged));
        const tagging = new Set((items || []).filter(tagged).map(i => i.plugin));
        return (items || []).filter(i => i.state !== 'installed'
            && (serving.has(i) || (plain.includes(i) && !tagging.has(i.plugin))));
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
    // a page whose ability is missing and that offers a plugin for it: the offer comes first, the rest of the page is
    // dimmed (owner 2026-12-08: a small grey button in the side column, the unusable rest drew the eye)
    function blocksPage(suggested) {
        return Array.isArray(suggested) && suggested.length > 0;
    }

    // --- choosing a page's models (owner 2026-12-08: after installing ai-serve-image the video page got whatever its
    // setup.sh downloaded; "Es braucht eine Auswahl, welche Modelle (basierend auf Empfehlungen vorausgewählt) genutzt
    // werden sollten."). A page names its purpose; the plugins tag their items with `tasks` and mark `suggested` ones
    // per machine (`fits`, `why`). Speech pages pick by capability (their plugins don't tag).
    const PURPOSES = {
        image: { capabilities: ['image'], tasks: ['image'] },    // create images, compare
        edit: { capabilities: ['image'], tasks: ['edit'] },      // edit, style
        layout: { capabilities: ['image'], tasks: ['image'] },   // MOSS only (the page passes `only`)
        video: { capabilities: ['video', 'image'], tasks: ['video'] },
        cutout: { capabilities: ['image'], tasks: ['cutout'] },
        tts: { capabilities: ['tts'], tasks: null },
        stt: { capabilities: ['stt'], tasks: null },
    };
    const key = i => `${i.plugin}/${i.id}`;
    const tagged = i => Array.isArray(i.tasks) && i.tasks.length > 0;
    // the items that serve a page's purpose: by task where the plugin tags its items; a plugin that tags none of
    // them (older plugins) has all of its items of the purpose's capabilities shown -- the owner picks
    function forPurpose(items, purpose, only = null) {
        const p = PURPOSES[purpose];
        if (!p) return [];
        const list = items || [];
        const tagging = new Set(list.filter(tagged).map(i => i.plugin));
        return list.filter(i => {
            if (only && !only.includes(i.id)) return false;
            if (!p.tasks) return p.capabilities.includes(i.capability);
            if (tagged(i)) return i.tasks.some(t => p.tasks.includes(t));
            return p.capabilities.includes(i.capability) && !tagging.has(i.plugin);
        });
    }
    const selectable = i => i.state === 'missing' || i.state === 'failed';
    // the checklist: suggested ones that fit come first and are ticked, ones that don't fit come last and unticked;
    // `picks` (key -> bool) are the owner's own ticks and win. Totals over the ticked ones.
    function checklist(items, purpose, { only = null, picks = null } = {}) {
        const rank = i => (i.suggested && i.fits !== false ? 0 : i.fits === false ? 2 : 1);
        const rows = forPurpose(items, purpose, only)
            .map((item, n) => ({ item, n }))
            .sort((a, b) => rank(a.item) - rank(b.item) || a.n - b.n)
            .map(({ item }) => {
                const can = selectable(item);
                const own = picks && picks.has(key(item)) ? !!picks.get(key(item)) : null;
                const checked = can && (own !== null ? own : !!item.suggested && item.fits !== false);
                return { key: key(item), item, checked, selectable: can, fits: item.fits === false ? false : item.fits ?? null };
            });
        const ticked = rows.filter(r => r.checked);
        const sized = ticked.filter(r => typeof r.item.size_mb === 'number');
        return {
            rows,
            count: ticked.length,
            total_mb: sized.reduce((s, r) => s + r.item.size_mb, 0),
            unknown: ticked.length - sized.length,
            installed: rows.some(r => r.item.state === 'installed'),
        };
    }
    // the page keeps its prominent "missing" mode while it says it has no usable model (`hinted`), none of its
    // purpose is installed and there is something to choose or already coming
    function needsChoice(list, hinted) {
        return !!hinted && !!list && !list.installed
            && list.rows.some(r => r.selectable || r.item.state === 'downloading');
    }
    // the ticked models download one after another: the next one only when nothing downloads; keys whose item is
    // gone, installed or already downloading drop out of the line
    function nextDownload(queue, items) {
        const byKey = new Map((items || []).map(i => [key(i), i]));
        const rest = (queue || []).filter(k => byKey.has(k) && selectable(byKey.get(k)));
        if ((items || []).some(i => i.state === 'downloading') || !rest.length) return { key: null, queue: rest };
        return { key: rest[0], queue: rest.slice(1) };
    }
    // which plugin to start once its install is done: the id its manifest will have (ai-serve-image -> comfyui)
    function startId(plugin, job) {
        return (plugin && plugin.manifest_id) || (job && job.plan && job.plan.manifest_id) || (plugin && plugin.id);
    }
    const TEXTS = ['This page has no model of its kind yet', 'Choose the models for this page',
                   'Recommended for this machine are ticked.', 'Download selected ({size})', 'Download selected',
                   'recommended', 'doesn\'t fit here', 'installed', 'waiting in line', 'Selected: {size}',
                   '{n} of unknown size', 'Free on disk: {size}', 'Nothing selected.', 'The owner can choose and download them.',
                   '{name} is set up – starting it …'];
    return { missing, missingFor, sizeText, stateText, downFor, suggest, blocksPage, PAGE_PLUGINS,
             PURPOSES, forPurpose, checklist, needsChoice, nextDownload, startId, TEXTS };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = DownloadRules;

const Downloads = (() => {
    if (typeof document === 'undefined') return null;
    let items = [], down = [], isOwner = false, loading = null, poll = null;
    let available = [], present = [], atHome = false;   // plugins to suggest (B4); at home = may install them
    const installs = new Map();        // plugin id -> its install job (POST /api/plugins/add)
    let installPoll = null;
    // plugins being started from this page: manifest id -> {host (the waiting block, kept across re-renders), name,
    // repo (the install id it came from, if any), capabilities}
    const starting = new Map();
    const picks = new Map();           // the owner's own ticks in a checklist: "<plugin>/<item>" -> bool
    let queue = [];                    // ticked models still to download, one after another
    let freeMb = null;                 // free disk, when the gateway says it (GET /api/plugins/installs free_mb)
    const panels = new Map();          // element -> {capability, hint, only, plugins, purpose}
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
            freeMb = typeof list.free_mb === 'number' ? list.free_mb : null;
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
        if (queue.length) pump();
        if (items.some(i => i.state === 'downloading') || queue.length) poll = setTimeout(refresh, 3000);
    }

    // the next ticked model, once nothing downloads any more
    async function pump() {
        const { key, queue: rest } = DownloadRules.nextDownload(queue, items);
        queue = rest;
        const i = key && items.find(x => `${x.plugin}/${x.id}` === key);
        if (i) await start(i, null);
    }

    function downloadSelected(list, btn) {
        btn.disabled = true;
        queue = list.rows.filter(r => r.checked).map(r => r.key);
        for (const k of queue) picks.set(k, true);
        renderAll();
        pump();
    }

    function ready() {
        if (!loading) loading = refresh();
        return loading;
    }

    async function start(i, btn) {
        if (btn) btn.disabled = true;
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
                    const p = available.find(a => a.id === pid) || { id: pid, name: pid, capabilities: [] };
                    addLog(tx('{name} is set up – starting it …', { name: p.name }), 'success');
                    // start it right away (it has no models yet): then the page shows which of its models to get
                    runStart(DownloadRules.startId(p, now), p.name, p.capabilities || [], p.id);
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
                // the gateway measures what setup.sh downloaded so far (estimated; the total when the offer says it)
                const pr = job.progress || null;
                const prog = progressRow(pr && pr.total_mb ? pr.done_mb / pr.total_mb : null, `plugin:${p.id}`);
                if (pr && pr.done_mb > 0) text.append(el('div', 'small dl-state', pr.total_mb
                    ? tx('about {done} of {total} so far', { done: DownloadRules.sizeText(pr.done_mb).replace('~', ''), total: DownloadRules.sizeText(pr.total_mb).replace('~', '') })
                    : tx('about {done} so far', { done: DownloadRules.sizeText(pr.done_mb).replace('~', '') })));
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
            const btn = el('button', 'btn btn-primary dl-install', tx('Install {name}', { name: p.name }));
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

    // start a plugin (after its install, or one that isn't running); the waiting block lives in `host`, which the
    // panels re-attach on every render
    async function runStart(id, name, capabilities, repo = null) {
        if (starting.has(id)) return;
        const host = el('div', 'dl-starting');
        starting.set(id, { host, name, repo, capabilities });
        renderAll();
        const wait = Waiting.start(host, { label: tx('Starting {name} … the first start can take a few minutes.', { name }),
                                           capability: capabilities });
        try {
            await api(`/api/plugins/${encodeURIComponent(id)}/start`, 'POST', {}, { wait });
            addLog(tx('{name} is running.', { name }), 'success');
        } catch (err) {
            addLog(tx('{name} didn\'t start: {err}', { name, err: err.message }), 'error');
        }
        wait.stop();
        starting.delete(id);
        loading = null;
        await refresh();
        // its models and downloads are there now: pages of that capability load their lists again
        for (const c of capabilities) window.dispatchEvent(new CustomEvent('sw-installed', { detail: { capability: c } }));
    }

    function startPlugin(d, btn) {
        btn.disabled = true;
        runStart(d.plugin, d.plugin_name, [d.capability]);
    }

    // the checklist of the page's models: tick, see the total, download the ticked ones one after another
    function choiceBox(list) {
        const box = el('div', 'dl-choose');
        const head = el('div', 'dl-choose-head');
        head.append(el('strong', null, tx('Choose the models for this page')));
        if (list.rows.some(r => r.item.suggested)) head.append(el('div', 'muted small', tx('Recommended for this machine are ticked.')));
        box.append(head);
        const queued = new Set(queue);
        for (const r of list.rows) {
            const i = r.item;
            const row = el('label', 'dl-pick' + (r.fits === false ? ' dl-nofit' : '') + (i.state === 'failed' ? ' failed' : ''));
            const cb = el('input');
            cb.type = 'checkbox';
            cb.checked = r.checked;
            cb.disabled = !r.selectable || !isOwner || queued.has(r.key);
            cb.addEventListener('change', () => { picks.set(r.key, cb.checked); renderAll(); });
            const text = el('div', 'dl-text');
            const name = el('div', 'dl-pick-name');
            name.append(el('strong', null, i.label || i.id));
            if (i.suggested) name.append(el('span', 'dl-badge', tx('recommended')));
            if (r.fits === false) name.append(el('span', 'dl-badge dl-badge-warn', tx('doesn\'t fit here')));
            text.append(name, el('div', 'muted small', [DownloadRules.sizeText(i.size_mb), i.license].filter(Boolean).join(' · ')));
            if (i.why) text.append(el('div', 'small dl-why', tx(i.why)));
            if (i.description) text.title = tx(i.description);
            const state = i.state === 'installed' ? tx('installed') : queued.has(r.key) ? tx('waiting in line') : DownloadRules.stateText(i);
            if (state) text.append(el('div', 'small dl-state', state));
            if (i.state === 'downloading') {
                const prog = progressRow(i.done_mb != null && i.size_mb ? i.done_mb / i.size_mb : null, `item:${r.key}`);
                if (prog) text.append(prog);
            }
            row.append(cb, text);
            box.append(row);
        }
        const foot = el('div', 'dl-choose-foot');
        const sum = el('div', 'small');
        const size = DownloadRules.sizeText(list.total_mb) || '0';
        const parts = [list.count ? tx('Selected: {size}', { size }) : tx('Nothing selected.')];
        if (list.unknown) parts.push(tx('{n} of unknown size', { n: list.unknown }));
        if (freeMb !== null) parts.push(tx('Free on disk: {size}', { size: DownloadRules.sizeText(freeMb).replace('~', '') }));
        sum.textContent = parts.join(' · ');
        foot.append(sum);
        if (isOwner) {
            const btn = el('button', 'btn btn-primary', list.count && list.total_mb
                ? tx('Download selected ({size})', { size }) : tx('Download selected'));
            btn.type = 'button';
            btn.disabled = !list.count || queue.length > 0;
            btn.addEventListener('click', () => downloadSelected(list, btn));
            foot.append(btn);
        } else {
            foot.append(el('div', 'muted small', tx('The owner can choose and download them.')));
        }
        box.append(foot);
        return box;
    }

    function render(box, { capability, hint, only, plugins, purpose }) {
        const caps = purpose && DownloadRules.PURPOSES[purpose] ? DownloadRules.PURPOSES[purpose].capabilities : [capability];
        const startingHere = [...starting].filter(([, s]) => (s.repo && (plugins || []).includes(s.repo))
            || s.capabilities.some(c => caps.includes(c)));
        const busy = new Set(startingHere.map(([id]) => id));
        const stopped = [...new Map(caps.flatMap(c => DownloadRules.downFor(down, c)).map(d => [d.plugin, d])).values()]
            .filter(d => !busy.has(d.plugin));
        const suggested = DownloadRules.suggest(available, present, capability, plugins, !!hint);
        const list = purpose ? DownloadRules.checklist(items, purpose, { only, picks }) : null;
        const choosing = DownloadRules.needsChoice(list, !!hint);
        // while the page chooses its models, the checklist replaces the plain list of downloads
        const missing = capability === false || choosing ? [] : DownloadRules.missingFor(items, capability, only, purpose);
        const hereBefore = new Set(startingHere.filter(([, s]) => box.contains(s.host)).map(([id]) => id));
        box.replaceChildren();
        const installing = [...installs.keys()].some(id => (plugins || []).includes(id)
            && !['done', 'declined', 'cancelled'].includes((installs.get(id) || {}).state));
        const pluginMissing = DownloadRules.blocksPage(suggested) || installing;
        const blocking = pluginMissing || startingHere.length > 0 || choosing;
        box.classList.toggle('dl-missing', blocking);
        dimAround(box, blocking);
        if (blocking) box.append(el('div', 'dl-missing-title', pluginMissing
            ? tx('This page needs a plugin that isn\'t installed yet') : tx('This page has no model of its kind yet')));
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
        for (const [id, s] of startingHere) {   // a plugin starting (after its install): its waiting block
            const row = el('div', 'dl-row');
            const text = el('div', 'dl-text');
            text.append(el('strong', null, s.name));
            // the block is one element: it stays where it was, else comes to a visible panel
            if (hereBefore.has(id) || !s.host.isConnected || box.offsetParent !== null) text.append(s.host);
            row.append(text);
            box.append(row);
        }
        if (choosing) box.append(choiceBox(list));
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
            row.append(text);
            if (isOwner) {
                const btn = el('button', 'btn btn-secondary btn-sm', tx('Start {name}', { name: d.plugin_name }));
                btn.type = 'button';
                btn.addEventListener('click', () => startPlugin(d, btn));
                row.append(btn);
            } else {
                row.append(el('span', 'muted small', tx('The owner can start it.')));
            }
            box.append(row);
        }
        box.hidden = !hint && !missing.length && !stopped.length && !suggested.length && !startingHere.length;
    }

    // dim everything of the page around `box` (its siblings on every level up to the page) while it blocks the page
    function dimAround(box, on) {
        const page = box.closest('.dashboard');
        if (!page) return;
        for (const e of page.querySelectorAll('.dl-dimmed')) if (!on || e.contains(box)) e.classList.remove('dl-dimmed');
        if (!on) return;
        for (let node = box; node && node !== page; node = node.parentElement) {
            for (const sib of node.parentElement ? node.parentElement.children : []) {
                if (sib !== node && !sib.contains(box)) sib.classList.add('dl-dimmed');
            }
        }
    }

    function renderAll() {
        for (const [box, opts] of panels) if (box.isConnected) render(box, opts);
    }

    // Show what `capability` could still download in `box`; `hint` (optional) explains a missing ability;
    // `only` (optional) narrows the offer to these item ids.
    // `plugins` (optional): the plugins this page suggests when its ability is missing (DownloadRules.PAGE_PLUGINS)
    // `purpose` (optional, DownloadRules.PURPOSES): while the page has no usable model (`hint`), the models of this
    // purpose are offered as a checklist and the page stays in its prominent "missing" mode
    function panel(box, capability, hint = '', only = null, plugins = null, purpose = null) {
        if (!box) return;
        panels.set(box, { capability, hint, only, plugins, purpose });
        ready().then(() => render(box, { capability, hint, only, plugins, purpose }));
    }

    return { panel, ready, refresh, items: () => items, down: () => down, isOwner: () => isOwner };
})();
