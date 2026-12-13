// "Notices" (Access & API): what may pop up as a system notification through the menu bar icon (GET/PUT
// /api/notices/settings; backend/notices.py, rules backend/notice_rules.py) and what waits right now (GET /api/notices).
// The settings decide what pops up; the list here shows everything that waits.
const NOTICE_KIND_TEXT = {
    needs_you: () => tx('Waits for you (a yes, a setup)'),
    done: () => tx('Done: a job you started has finished'),
    problem: () => tx('Problems only you can fix (once they happened again)'),
};

async function saveNoticeSettings(settings, what) {
    try {
        await api('/api/notices/settings', 'PUT', settings);
        addLog(what, 'system');
    } catch (err) {
        addLog(tx('Notices: {err}', { err: err.message }), 'error');
    }
    fetchNotices();
}

async function fetchNotices() {
    const box = document.getElementById('notice-settings');
    if (!box || (box.contains(document.activeElement) && document.activeElement !== document.body)) return;
    let s, now;
    try {
        [s, now] = await Promise.all([api('/api/notices/settings'), api('/api/notices')]);
    } catch (err) {
        box.replaceChildren(el('div', { class: 'empty-state', text: tx('Couldn\'t load: {err}', { err: err.message }) }));
        return;
    }
    const current = { enabled: s.enabled, kinds: [...s.kinds], muted: [...s.muted] };
    const check = (checked, label, onchange, disabled = false) => {
        const box = el('input', { type: 'checkbox' });
        box.checked = checked;
        box.disabled = disabled;
        box.addEventListener('change', () => { box.blur(); onchange(box.checked); });
        return el('label', { class: 'tool-outside' }, box, el('span', { text: label }));
    };
    const rows = [check(s.enabled, tx('Show notices as system notifications'), (on) =>
        saveNoticeSettings({ ...current, enabled: on }, on ? tx('Notices: on') : tx('Notices: off')))];
    rows.push(el('h4', { class: 'tool-group', text: tx('Which kinds') }));
    for (const k of s.kinds_known) {
        rows.push(check(s.kinds.includes(k), (NOTICE_KIND_TEXT[k] || (() => k))(), (on) => {
            const kinds = on ? [...current.kinds, k] : current.kinds.filter(x => x !== k);
            saveNoticeSettings({ ...current, kinds }, tx('Notices: kinds changed'));
        }, !s.enabled));
    }
    rows.push(el('h4', { class: 'tool-group', text: tx('From whom') }));
    for (const src of s.sources) {
        rows.push(check(!s.muted.includes(src.id), src.name, (on) => {
            const muted = on ? current.muted.filter(x => x !== src.id) : [...current.muted, src.id];
            saveNoticeSettings({ ...current, muted }, on ? tx('Notices from {name}: on', { name: src.name })
                                                          : tx('Notices from {name}: off', { name: src.name }));
        }, !s.enabled));
    }
    rows.push(el('h4', { class: 'tool-group', text: tx('Waiting now') }));
    if (!now.notices.length) rows.push(el('div', { class: 'muted small', text: tx('Nothing waits.') }));
    for (const n of now.notices) {
        rows.push(el('div', { class: 'ms-row' },
            el('div', {}, el('strong', { text: n.text }),
               el('span', { class: 'muted', text: `  ${n.source} · ${(NOTICE_KIND_TEXT[n.kind] || (() => n.kind))()}${n.allowed ? '' : ' · ' + tx('doesn\'t pop up')}` }))));
    }
    box.replaceChildren(...rows);
}

document.addEventListener('DOMContentLoaded', () => {
    fetchNotices();
    setInterval(() => { if (document.getElementById('api-doc-tab')?.classList.contains('active')) fetchNotices(); }, 5000);
});
