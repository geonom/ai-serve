// "Plugins" on Apps & Services (owner, 2026-12-03, step B3; moved there 2026-12-08): the plugins ai-serve can install (GET
// /api/plugins/available), any other by its git URL, and the installs (POST /api/plugins/add -> a job). Before a
// plugin's setup.sh runs, its plan is shown and waits for "Run setup" -- nothing of the repository ran before. Rules:
// backend/plugins/install.py. Uses el()/api()/addLog()/tx() from services.js/app.js; names from plugins are set as
// text, never as markup.
let pluginStorePoll = null;

function pluginSize(gb) {
    return gb === null || gb === undefined ? '' : `~${gb.toLocaleString(I18N.locale, { maximumFractionDigits: 1 })} GB`;
}

const PLUGIN_STATE = () => ({
    installed: tx('installed'), missing: '', unsupported: tx('not for this system'),
    not_set_up: tx('downloaded, not set up yet'),
    unpublished: tx('not published yet'),
});

async function pluginAdd(body, label) {
    try {
        await api('/api/plugins/add', 'POST', body);
        addLog(tx('{name}: cloning …', { name: label }), 'system');
    } catch (err) {
        addLog(tx('{name}: not installed: {err}', { name: label, err: err.message }), 'error');
    }
    fetchPluginStore();
}

async function pluginJobAction(job, action) {
    try {
        await api(`/api/plugins/add/${encodeURIComponent(job.id)}/${action}`, 'POST');
    } catch (err) {
        addLog(tx('{name}: {err}', { name: job.folder, err: err.message }), 'error');
    }
    fetchPluginStore();
}

function renderPluginJob(j) {
    const plan = j.plan || {};
    const name = plan.name || j.folder;
    const box = el('div', { class: 'ms-row plugin-job' });
    const main = el('div', {});
    const text = {
        cloning: j.mode === 'resume' ? tx('Checking …') : tx('Cloning and checking …'),
        awaiting_confirmation: tx('Ready to set up -- please check:'),
        setting_up: j.attempt > 1 ? tx('Setting up again (attempt {n}) …', { n: j.attempt }) : tx('Setting up … this can take a while'),
        waiting_for_network: !j.plan
            ? tx('No connection -- waiting for the network; the download goes on by itself.')
            : tx('No connection -- waiting for the network; the setup goes on by itself.'),
        done: tx('Installed. It shows up under Apps & Services; its models under Downloads.'),
        failed: j.network ? tx('No connection: {err}', { err: j.error || '?' }) : tx('Failed: {err}', { err: j.error || '?' }),
        declined: j.note || tx('Not set up.'),
        cancelled: j.note || tx('Stopped.'),
    }[j.state] || j.state;
    main.append(el('strong', { text: name }), el('div', { class: j.state === 'failed' ? 'tone-bad small' : 'muted small', text }));
    if (j.state === 'awaiting_confirmation') {
        const facts = [
            [tx('Folder'), plan.folder], [tx('From'), plan.repo],
            [tx('Provides'), (plan.provides || []).join(', ')], [tx('Size'), pluginSize(plan.size_gb)],
            [tx('Licence'), plan.license], [tx('Will run'), plan.setup ? plan.setup.command.join(' ') : (plan.start || []).join(' ')],
        ].filter(([, v]) => v);
        for (const [k, v] of facts) main.append(el('div', { class: 'small' }, el('span', { class: 'muted', text: `${k}: ` }), el('code', { text: v })));
        main.append(el('div', { class: 'small tone-warn', text: plan.setup
            ? tx('setup.sh comes from this repository and runs with your rights. Nothing of it ran yet.')
            : tx('It has no setup step: its start command comes from this repository and runs with your rights whenever it is needed. Nothing of it ran yet.') }));
        main.append(el('div', { class: 'small tone-warn', text: tx('Once installed, it can reach everything your account can: look at the repository first, or have an assistant such as Claude review it.') }));
    }
    if (['setting_up', 'failed', 'waiting_for_network'].includes(j.state) && j.output && j.output.length) {
        main.append(el('pre', { class: 'plugin-output small', text: j.output.slice(-8).join('\n') }));
    }
    box.append(main);
    const buttons = el('div', { class: 'plugin-job-actions' });
    if (j.state === 'awaiting_confirmation') {
        buttons.append(el('button', { class: 'btn btn-primary btn-sm', text: plan.setup ? tx('Run setup') : tx('Allow it to start'), onclick: (e) => { e.target.disabled = true; pluginJobAction(j, 'confirm'); } }),
                       el('button', { class: 'btn btn-secondary btn-sm', text: tx('Not now'), onclick: (e) => { e.target.disabled = true; pluginJobAction(j, 'decline'); } }));
    } else if (j.state === 'setting_up' || j.state === 'waiting_for_network') {
        buttons.append(el('button', { class: 'btn btn-secondary btn-sm', text: tx('Stop'), onclick: (e) => { e.target.disabled = true; pluginJobAction(j, 'cancel'); } }));
    } else if (j.state === 'failed' && j.retryable) {
        // owner 2026-12-12: next to an error there was nothing to click
        buttons.append(el('button', { class: 'btn btn-primary btn-sm', text: tx('Try again'), onclick: (e) => { e.target.disabled = true; pluginJobAction(j, 'retry'); } }));
    }
    box.append(buttons);
    return box;
}

async function fetchPluginStore() {
    const box = document.getElementById('plugin-store');
    if (!box || (box.contains(document.activeElement) && document.activeElement !== document.body
                 && document.activeElement.tagName === 'INPUT')) return;
    let avail, jobs;
    try {
        [avail, jobs] = await Promise.all([api('/api/plugins/available'), api('/api/plugins/add')]);
    } catch (err) {
        box.replaceChildren(el('div', { class: 'empty-state', text: tx('Couldn\'t load: {err}', { err: err.message }) }));
        return;
    }
    const rows = [];
    const recent = (jobs.jobs || []).filter(j => Date.now() / 1000 - j.updated < 3600 || !['done', 'declined', 'cancelled'].includes(j.state));
    for (const j of recent) rows.push(renderPluginJob(j));
    const busy = new Set(recent.filter(j => !['done', 'failed', 'declined', 'cancelled'].includes(j.state)).map(j => j.folder));
    const waitingForYes = new Set(recent.filter(j => j.state === 'awaiting_confirmation').map(j => j.folder));
    const states = PLUGIN_STATE();
    const missing = avail.plugins.filter(p => p.state !== 'installed');
    const installed = avail.plugins.filter(p => p.state === 'installed');
    const installable = missing.filter(p => p.state === 'missing' || p.state === 'not_set_up');
    // what is missing, said first and plainly (owner 2026-12-08: the card didn't show that it lists something not
    // installed; the overview points here too)
    rows.push(el('div', { class: installable.length ? 'plugin-summary has-missing' : 'plugin-summary' },
        installable.length ? tx('{n} not installed yet', { n: installable.length }) : tx('All known plugins are installed.'),
        el('span', { class: 'muted', text: '  ' + tx('{n} installed', { n: installed.length }) })));
    showPluginsNote(installable.length);
    for (const p of missing) {
        const meta = [p.capabilities.join(', '), pluginSize(p.size_gb), p.license, p.official ? '' : (p.id ? tx('your entry') : tx('added by URL'))].filter(Boolean).join(' · ');
        const key = p.folder || p.id;
        // not set up: a folder here waits for the yes -- its plan again, nothing is cloned (owner 2026-12-09)
        const btn = busy.has(key) ? el('span', { class: 'muted small', text: waitingForYes.has(key) ? tx('waiting for your yes, above') : tx('installing …') })
            : p.state === 'missing'
                ? el('button', { class: 'btn btn-primary', text: tx('Install'), onclick: (e) => { e.target.disabled = true; pluginAdd({ id: p.id }, p.name); } })
                : p.state === 'not_set_up' && p.folder
                    ? el('div', { class: 'plugin-job-actions' }, el('span', { class: 'muted small', text: states[p.state] }),
                         el('button', { class: 'btn btn-primary', text: tx('Set up …'), onclick: (e) => { e.target.disabled = true; pluginAdd(p.id ? { id: p.id } : { folder: p.folder }, p.name); } }))
                    : el('span', { class: 'muted small', text: states[p.state] });
        // what it does in plain words, what it does on this kind of machine, its models' licences (owner's Mac test)
        rows.push(el('div', { class: 'ms-row plugin-missing' },
            el('div', {}, el('strong', { text: tx(p.name) }), el('span', { class: 'muted', text: `  ${meta}` }),
               p.description ? el('div', { class: 'small', text: tx(p.description) }) : null,
               p.here ? el('div', { class: 'small plugin-here', text: tx(p.here) }) : null,
               p.model_licenses ? el('div', { class: 'muted small', text: tx(p.model_licenses) }) : null),
            btn));
    }
    // installed ones as a list with each one's version (the state of its repository)
    for (const p of installed) {
        const v = p.version;
        const version = v ? (v.tag || `${v.commit} · ${v.date}`) : tx('version unknown');
        rows.push(el('div', { class: 'ms-row plugin-installed' },
            el('div', {}, el('strong', { text: tx(p.name) }), el('span', { class: 'muted small', text: `  ${tx('installed')} · ${version}` }),
               p.here ? el('div', { class: 'muted small', text: tx(p.here) }) : null)));
    }
    for (const e of avail.errors || []) rows.push(el('div', { class: 'tone-bad small', text: e }));

    // any other plugin, by its git URL -- the same checks as `./ai-serve plugin add`
    const url = el('input', { type: 'url', class: 'r-input', placeholder: 'https://github.com/<owner>/<plugin>', 'aria-label': tx('Git URL of a plugin') });
    const folder = el('input', { type: 'text', class: 'r-input plugin-folder', placeholder: tx('folder (optional)'), 'aria-label': tx('Folder name') });
    const add = el('button', { class: 'btn btn-secondary btn-sm', text: tx('Add'), onclick: () => {
        const u = url.value.trim();
        if (!u) return;
        const body = { url: u };
        if (folder.value.trim()) body.name = folder.value.trim();
        pluginAdd(body, u.split('/').pop());
    } });
    rows.push(el('div', { class: 'plugin-add-url' },
        el('span', { class: 'muted small', text: tx('Another plugin by its git URL:') }), url, folder, add));
    box.replaceChildren(...rows);
    clearTimeout(pluginStorePoll);
    if (busy.size) pluginStorePoll = setTimeout(fetchPluginStore, 2000);
}

// the overview's and Apps & Services' line "N more plugins available" -> this card (in Apps & Services, where the
// installed ones stand -- owner's Mac test 2026-12-08: it was looked for there, not under Compute & models)
function showPluginsNote(n) {
    for (const [id, text] of [['overview-plugins-note', tx('{n} more official plugins available -- install them under Apps & Services', { n })],
                              ['services-plugins-note', tx('{n} more official plugins available -- install', { n })]]) {
        const a = document.getElementById(id);
        if (!a) continue;
        a.hidden = !n;
        a.textContent = text;
        a.onclick = (e) => {
            e.preventDefault();
            document.querySelector('.tab-link[data-tab="services"]')?.click();
            setTimeout(() => document.getElementById('plugins-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 150);
        };
    }
}

document.addEventListener('DOMContentLoaded', () => {
    fetchPluginStore();
    document.querySelector('.tab-link[data-tab="services"]')?.addEventListener('click', fetchPluginStore);
});
