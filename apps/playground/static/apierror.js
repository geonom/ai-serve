// A readable line out of a gateway's error answer (2026-11-26: FastAPI's field errors are a list, which showed as
// "[object Object]"), and what to tell a visitor (2026-11-27: "needs 18271 MB, 6427 MB free …" in a toast that
// disappeared, while the result area just reset). Pure (tests: tests/apierror.test.mjs).
const _tx = (typeof tx === 'function') ? tx : (s, v) => s.replace(/\{(\w+)\}/g, (_, k) => (v || {})[k] ?? `{${k}}`);

function errorText(body, status) {
    const d = body && (body.detail !== undefined ? body.detail : body.error);
    if (typeof d === 'string' && d) return d;
    if (Array.isArray(d) && d.length) {
        return d.map(e => {
            if (!e || typeof e !== 'object') return String(e);
            const where = Array.isArray(e.loc) ? e.loc.filter(p => p !== 'body' && p !== 'query').join('.') : '';
            return where ? `${where}: ${e.msg}` : String(e.msg || '');
        }).join('; ');
    }
    if (d && typeof d === 'object' && typeof d.message === 'string') return d.message;
    return `HTTP error ${status}`;
}

// Why a plugin can't serve (owner's Mac test 2026-12-08): on 503 the gateway says it in X-AI-Serve-Plugin-State --
// busy (it runs but is busy, e.g. loading a model; with Retry-After), down (not running and couldn't be started),
// port_taken (its port is used by another program). Anything else = not said.
const PLUGIN_STATES = ['busy', 'down', 'port_taken'];
function pluginState(status, header) {
    if (status !== 503 || typeof header !== 'string') return null;
    const s = header.trim().toLowerCase();
    return PLUGIN_STATES.includes(s) ? s : null;
}
const STATE_TEXTS = [
    'It is still getting ready (a model is being loaded) – please try again in a moment.',
    'The service for this is not running and could not be started. It can be started in ai-serve under Apps & Services; its log says why.',
    'The service for this can\'t start: its port is used by another program (perhaps a second ai-serve). Close that program or give the service another port.',
];

// {text: what a visitor reads, details: the technical message (for the log), retry: whether trying again later helps}
// `state`: the gateway's plugin state (pluginState), when it sent one
function friendly(status, text, state) {
    const details = String(text || '');
    if (state === 'busy') return { text: _tx(STATE_TEXTS[0]), details, retry: true };
    if (state === 'down') return { text: _tx(STATE_TEXTS[1]), details, retry: false };
    if (state === 'port_taken') return { text: _tx(STATE_TEXTS[2]), details, retry: false };
    if (status === 507) return { text: _tx('The graphics cards are busy right now – please try again in a minute.'), details, retry: true };
    if (status === 503) return { text: _tx('This part is starting or not running – please try again in a moment.'), details, retry: true };
    if (status === 409) return { text: _tx('Busy with another request – please try again shortly.'), details, retry: true };
    if (status >= 500) return { text: _tx('Something went wrong on the server.'), details, retry: true };
    return { text: details || _tx('The request was refused.'), details, retry: false };
}

errorText.friendly = friendly;
errorText.pluginState = pluginState;
errorText.STATE_TEXTS = STATE_TEXTS;
if (typeof module !== 'undefined' && module.exports) module.exports = errorText;
