// Feedback during a long step (owner's Mac test 2026-12-08: "WhisperX transcribes… (the first time, the model is
// loaded)" and nothing more -- no time, no bar; one couldn't tell whether anything happened). Every page that waits
// more than a few seconds shows the same small block: what runs, "running for 1:23", and where known a bar and the
// last message -- from its job (video, music, ComfyUI) or from the plugin that is loading a model (GET /sw/loading,
// a summary of the gateway's /api/plugins `status.loading`, polled while the step runs). A plugin that answers 503
// with X-AI-Serve-Plugin-State: busy is not an error: the block says "getting ready …" and the request is sent again
// after Retry-After. Pure rules first (tests: node --test tests/progress.test.mjs), then the DOM part.

const WaitRules = (() => {
    const _t = (typeof tx === 'function') ? tx : (s, v) => s.replace(/\{(\w+)\}/g, (_, k) => (v || {})[k] ?? `{${k}}`);
    const _errors = (typeof errorText !== 'undefined') ? errorText
        : (typeof require === 'function' ? require('./apierror.js') : { pluginState: () => null });

    const TEXTS = ['running for {t}', 'loading {what} … {done} of {total} {unit}', 'loading {what} … {done} {unit}',
                   'loading {what} …', 'a model', 'getting ready … next try in {s} s', 'getting ready …'];

    function clock(seconds) {
        const s = Math.max(0, Math.floor(Number(seconds) || 0));
        const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = String(s % 60).padStart(2, '0');
        return h ? `${h}:${String(m).padStart(2, '0')}:${r}` : `${m}:${r}`;
    }
    const runningFor = seconds => _t('running for {t}', { t: clock(seconds) });

    const num = v => (typeof v === 'number' && isFinite(v) && v >= 0) ? v : null;
    function loadingFraction(l) {
        const done = num(l && l.done_mb), total = num(l && l.total_mb);
        if (done === null || !total) return null;
        return Math.min(1, done / total);
    }
    // job progress: 0..1 (video, audio jobs) or percent (ComfyUI)
    function jobFraction(p) {
        const v = num(p);
        if (v === null) return null;
        return Math.min(1, v > 1 ? v / 100 : v);
    }
    function loadingText(l) {
        const what = (l && typeof l.what === 'string' && l.what.trim()) || _t('a model');
        const done = num(l && l.done_mb), total = num(l && l.total_mb);
        const gb = (total !== null ? total : done || 0) >= 10240;
        const locale = (typeof I18N !== 'undefined' && I18N.locale) || 'en-US';
        const fmt = v => gb ? (v / 1024).toLocaleString(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 })
                            : String(Math.floor(v));
        const unit = gb ? 'GB' : 'MB';
        let text = done !== null && total ? _t('loading {what} … {done} of {total} {unit}', { what, done: fmt(done), total: fmt(total), unit })
            : done !== null ? _t('loading {what} … {done} {unit}', { what, done: fmt(done), unit })
            : _t('loading {what} …', { what });
        if (l && typeof l.message === 'string' && l.message.trim()) text += ` · ${l.message.trim()}`;
        return text;
    }
    // the plugin of one of these capabilities that is loading something right now (rows of GET /sw/loading)
    function pickLoading(plugins, capabilities) {
        const want = [].concat(capabilities || []);
        if (!want.length) return null;
        return (plugins || []).find(p => p && p.loading && (p.capabilities || []).some(c => want.includes(c))) || null;
    }
    function retryAfterS(value) {
        const s = /^\s*\d+\s*$/.test(String(value ?? '')) ? parseInt(value, 10) : 5;
        return Math.min(30, Math.max(1, s));
    }
    // send until the plugin is no longer busy (at most maxWaitS of waiting); any other answer is given back as it is
    async function sendRetrying(doFetch, { onBusy = null, sleep = ms => new Promise(r => setTimeout(r, ms)),
                                           maxWaitS = 900, signal = null } = {}) {
        let waited = 0;
        for (;;) {
            const r = await doFetch();
            const state = _errors.pluginState(r.status, r.headers && r.headers.get('X-AI-Serve-Plugin-State'));
            if (state !== 'busy' || waited >= maxWaitS || (signal && signal.aborted)) return r;
            const s = retryAfterS(r.headers.get('Retry-After'));
            if (onBusy) onBusy(s, r);
            await sleep(s * 1000);
            waited += s;
            if (signal && signal.aborted) return r;
        }
    }
    return { TEXTS, clock, runningFor, loadingFraction, jobFraction, loadingText, pickLoading, retryAfterS, sendRetrying };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = WaitRules;

// ---------------------------------------------------------------------------------------------------- the block
// const w = Waiting.start(hostElement, { label, capability, startedAt });  w.update({ fraction, message, label });
// w.preparing(seconds);  w.stop();  -- the block replaces the host's content while it runs and is removed by stop()
const Waiting = (() => {
    if (typeof document === 'undefined') return null;
    const POLL_MS = 1500;

    function start(host, { label = '', capability = null, startedAt = null } = {}) {
        const box = document.createElement('div');
        box.className = 'pg-wait';
        box.setAttribute('role', 'status');
        const line = document.createElement('div');
        line.className = 'pg-wait-line';
        const what = document.createElement('span');
        const time = document.createElement('span');
        time.className = 'pg-wait-time';
        line.append(what, time);
        const bar = document.createElement('div');
        bar.className = 'pg-wait-bar';
        bar.hidden = true;
        const fill = document.createElement('div');
        fill.className = 'pg-wait-fill';
        bar.append(fill);
        const msg = document.createElement('div');
        msg.className = 'pg-wait-msg';
        box.append(line, bar, msg);
        if (host) host.replaceChildren(box);

        const t0 = Math.min(Date.now(), startedAt || Date.now());   // startedAt: a job that began before the page looked
        const job = { fraction: null, message: '' };
        let loading = null, preparingUntil = 0, stopped = false, pollTimer = null;

        function render() {
            what.textContent = job.label || label;
            const now = Date.now();
            time.textContent = WaitRules.runningFor((now - t0) / 1000);
            let fraction = job.fraction, text = job.message;
            if (loading) {
                fraction = WaitRules.loadingFraction(loading.loading);
                text = WaitRules.loadingText(loading.loading);
            }
            if (preparingUntil) {
                const left = Math.ceil((preparingUntil - now) / 1000);
                const ready = left > 0 ? tx('getting ready … next try in {s} s', { s: left }) : tx('getting ready …');
                text = text ? `${ready} · ${text}` : ready;
            }
            bar.hidden = fraction === null || fraction === undefined;
            if (!bar.hidden) fill.style.width = `${Math.round(fraction * 1000) / 10}%`;
            msg.textContent = text || '';
            msg.hidden = !text;
        }
        const tick = setInterval(() => { if (!stopped) render(); }, 1000);

        async function poll() {
            if (stopped || !capability) return;
            try {
                const r = await fetch('/sw/loading', { headers: { Accept: 'application/json' } });
                if (r.status === 401 || r.status === 403 || r.status === 404) return;   // not here: just the clock
                if (r.ok) loading = WaitRules.pickLoading((await r.json()).plugins, capability);
            } catch (e) { /* the clock keeps going */ }
            if (stopped) return;
            render();
            pollTimer = setTimeout(poll, POLL_MS);
        }
        render();
        poll();

        return {
            update({ fraction, message, label: l } = {}) {
                if (fraction !== undefined) job.fraction = WaitRules.jobFraction(fraction);
                if (message !== undefined) job.message = message || '';
                if (l !== undefined) job.label = l;
                preparingUntil = 0;
                render();
            },
            preparing(seconds) { preparingUntil = Date.now() + seconds * 1000; render(); },
            resume() { if (preparingUntil) { preparingUntil = 0; render(); } },   // sent again
            elapsed() { return (Date.now() - t0) / 1000; },
            stop() {
                stopped = true;
                clearInterval(tick);
                clearTimeout(pollTimer);
                box.remove();
            },
        };
    }
    return { start };
})();
