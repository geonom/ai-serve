/* pluginsettings.js -- a plugin's settings in its card on Apps & Services, one format for every plugin
 * (backend/plugins/settings.py, GET/PUT /api/plugins/<id>/settings; owner 2026-12-11). The plugin describes its fields
 * (switches, choices, texts, numbers, lists, secrets); this draws them the same way for all. A secret is never shown:
 * its field stays empty, and empty means "keep". The panel is built once per plugin and kept across the page's
 * refresh every few seconds, so what the owner is typing stays. */

const pluginSettingsPanels = new Map();   // plugin id -> panel element (kept while open)

function settingsText(obj, key, plural) {
    const own = obj[plural] && obj[plural][I18N.lang];
    return own || obj[key] || '';
}

function settingsInput(f) {
    const id = `ps-${f.key}-${Math.random().toString(36).slice(2, 8)}`;
    let input;
    if (f.type === 'bool') {
        input = el('input', { type: 'checkbox', id });
        input.checked = f.value === true;
    } else if (f.type === 'choice') {
        input = el('select', { id }, ...f.options.map(o => {
            const opt = el('option', { value: o.value, text: settingsText(o, 'label', 'labels') });
            if (o.value === f.value) opt.selected = true;
            return opt;
        }));
    } else if (f.type === 'number') {
        input = el('input', { type: 'number', id, step: f.integer ? '1' : 'any' });
        if (f.min !== null) input.min = String(f.min);
        if (f.max !== null) input.max = String(f.max);
        if (f.value !== null) input.value = String(f.value);
    } else if (f.type === 'list') {
        input = el('textarea', { id, rows: String(Math.max(2, Math.min(8, (f.value || []).length + 1))),
                                 placeholder: f.placeholder || tx('One entry per line') });
        input.value = (f.value || []).join('\n');
    } else if (f.type === 'secret') {
        input = el('input', { type: 'password', id, autocomplete: 'off',
                              placeholder: f.value && f.value.set ? tx('Saved -- leave empty to keep it') : '' });
    } else {
        input = el('input', { type: 'text', id, maxlength: String(f.max_length || 2000), placeholder: f.placeholder || '' });
        input.value = f.value || '';
    }
    input.dataset.key = f.key;
    input.dataset.kind = f.type;
    return { id, input };
}

function settingsValue(input) {
    const kind = input.dataset.kind;
    if (kind === 'bool') return input.checked;
    if (kind === 'number') return input.value === '' ? null : Number(input.value);
    if (kind === 'list') return input.value.split('\n').map(x => x.trim()).filter(Boolean);
    return input.value;
}

function renderSettingsForm(panel, pluginId, data) {
    const rows = data.fields.map(f => {
        const { id, input } = settingsInput(f);
        const label = el('label', { for: id, text: settingsText(f, 'label', 'labels') });
        const help = settingsText(f, 'help', 'helps');
        const err = el('div', { class: 'service-hint service-error', hidden: true, 'data-error-for': f.key });
        return el('div', { class: `plugin-setting plugin-setting-${f.type}` },
            f.type === 'bool' ? el('div', { class: 'plugin-setting-line' }, input, label) : label,
            f.type === 'bool' ? null : input,
            help ? el('div', { class: 'muted small', text: help }) : null, err);
    });
    const status = el('span', { class: 'muted small' });
    const save = el('button', { class: 'btn btn-primary btn-sm', type: 'submit', text: tx('Save') });
    const form = el('form', { class: 'plugin-settings-form' }, ...rows,
        data.note ? el('div', { class: 'muted small', text: data.note }) : null,
        el('div', { class: 'app-actions' }, save, status));
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const values = {};
        form.querySelectorAll('[data-key]').forEach(i => {
            const v = settingsValue(i);
            if (i.dataset.kind === 'number' && v === null) return;
            values[i.dataset.key] = v;
        });
        form.querySelectorAll('[data-error-for]').forEach(d => { d.hidden = true; d.textContent = ''; });
        save.disabled = true;
        status.textContent = tx('Saving…');
        try {
            const res = await fetch(`/api/plugins/${encodeURIComponent(pluginId)}/settings`, {
                method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ values }) });
            const body = await res.json().catch(() => ({}));
            if (res.status === 400 && body.detail && body.detail.errors) {
                const own = (body.detail.errors_i18n || {})[I18N.lang] || {};
                for (const [k, english] of Object.entries(body.detail.errors)) {
                    const msg = own[k] || english;
                    const box = form.querySelector(`[data-error-for="${CSS.escape(k)}"]`);
                    if (box) { box.textContent = msg; box.hidden = false; }
                    else status.textContent = msg;
                }
                if (!status.textContent || status.textContent === tx('Saving…')) status.textContent = tx('Not saved -- see the fields marked.');
                return;
            }
            if (!res.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${res.status}`);
            renderSettingsForm(panel, pluginId, body);
            const st = panel.querySelector('.plugin-settings-form .app-actions .muted');
            if (st) st.textContent = tx('Saved.');
            addLog(tx('Plugin {id}: settings saved', { id: pluginId }), 'system');
        } catch (err) {
            status.textContent = tx('Not saved: {err}', { err: err.message });
        } finally {
            save.disabled = false;
        }
    });
    panel.replaceChildren(el('h4', { text: tx('Settings') }), form);
}

function pluginSettingsPanel(pluginId) {
    let panel = pluginSettingsPanels.get(pluginId);
    if (panel) return panel;
    panel = el('div', { class: 'app-details plugin-settings' }, el('div', { class: 'muted small', text: tx('Loading…') }));
    pluginSettingsPanels.set(pluginId, panel);
    api(`/api/plugins/${encodeURIComponent(pluginId)}/settings`)
        .then(data => renderSettingsForm(panel, pluginId, data))
        .catch(err => panel.replaceChildren(el('div', { class: 'service-hint service-error',
            text: tx('Couldn\'t load the settings: {err}', { err: err.message }) })));
    return panel;
}

function closePluginSettings(pluginId) {
    pluginSettingsPanels.delete(pluginId);
}
