// ai-serve's setup page (installer/wizard.py). The token comes in the URL's fragment and is sent with every API call.
'use strict';

const DE = {
  'Set up ai-serve': 'ai-serve einrichten',
  intro: 'Alles ist freiwillig und lässt sich später ergänzen. Die Haken sind Vorschläge für diesen Rechner.',
  'Language model:': 'Sprachmodell:',
  'Set up': 'Einrichten',
  'Back to the choice': 'Zurück zur Auswahl',
  Details: 'Details',
  'ai-serve is set up and running.': 'ai-serve ist eingerichtet und läuft.',
  'done-hint': 'Beim nächsten Start öffnet ai-serve gleich das Dashboard.',
  'Open the dashboard': 'Dashboard öffnen',
  'none': 'keins',
  'This computer: {m}': 'Dieser Rechner: {m}',
  'Together about {n} GB, {free} GB free on the disk.': 'Zusammen etwa {n} GB, {free} GB frei auf der Platte.',
  'That is more than fits ({keep} GB should stay free).': 'Das ist mehr, als passt ({keep} GB sollen frei bleiben).',
  "Only ai-serve itself and llama.cpp (about 0.5 GB).": 'Nur ai-serve selbst und llama.cpp (etwa 0,5 GB).',
  'licence {l}': 'Lizenz {l}',
  'The setup page lost its key. Start the setup again.': 'Die Einrichtungsseite hat ihren Schlüssel verloren. Starte die Einrichtung neu.',
  'The setup has ended. You can close this tab.': 'Die Einrichtung ist beendet. Du kannst diesen Tab schließen.',
  'Waiting for the setup …': 'Warte auf die Einrichtung …',
  'Setup failed: {e}': 'Die Einrichtung ist fehlgeschlagen: {e}',
  'Starting ai-serve': 'ai-serve wird gestartet',
  "ai-serve's Python environment": 'Die Python-Umgebung von ai-serve',
  'llama.cpp for this machine': 'llama.cpp für diesen Rechner',
  '{done} of {total} MB': '{done} von {total} MB',
  'Step {n} of {total}': 'Schritt {n} von {total}',
  'about {done} of {total} GB so far': 'bisher etwa {done} von {total} GB',
  'running for {t}': 'läuft seit {t}',
  'not set up': 'nicht eingerichtet',
  'less than a minute': 'weniger als eine Minute',
  'about {n} min': 'etwa {n} Min.',
  '{a} left here, {b} in all': 'noch {a} hier, insgesamt noch {b}',
  '{a} left': 'noch {a}',
  // offers (installer/offers.py)
  'Language model Gemma 4 12B (also reads images)': 'Sprachmodell Gemma 4 12B (liest auch Bilder)',
  'Language model Gemma 4 E4B (also reads images)': 'Sprachmodell Gemma 4 E4B (liest auch Bilder)',
  'Language model Gemma 4 E2B (also reads images)': 'Sprachmodell Gemma 4 E2B (liest auch Bilder)',
  'Speech output (Chatterbox Multilingual)': 'Sprachausgabe (Chatterbox Multilingual)',
  'Fast speech output on the CPU (Piper)': 'Schnelle Sprachausgabe auf dem Prozessor (Piper)',
  'Speech recognition (Whisper)': 'Spracherkennung (Whisper)',
  'Images from text (Iris-3B Turbo)': 'Bilder aus Text (Iris-3B Turbo)',
  'Image editing + more image models (ComfyUI)': 'Bildbearbeitung und weitere Bildmodelle (ComfyUI)',
  'Reads text aloud in many languages, with a cloned voice': 'Liest Text in vielen Sprachen vor, mit einer geklonten Stimme',
  'Reads text aloud in many languages, with a cloned voice -- through MLX': 'Liest Text in vielen Sprachen vor, mit einer geklonten Stimme – über MLX',
  'Reads text aloud quickly without a GPU (a Raspberry Pi too); fixed voices -- German Thorsten, English LJSpeech, more in Downloads --, no cloning; a separate plugin from github.com/geonom/ai-serve-piper':
    'Liest schnell vor, ohne Grafikkarte (auch auf einem Raspberry Pi); feste Stimmen – Deutsch Thorsten, Englisch LJSpeech, weitere unter Downloads –, kein Klonen; ein eigenes Plugin von github.com/geonom/ai-serve-piper',
  'Images from descriptions in ~5-15 s; English lettering in images comes out clean, German does not':
    'Bilder aus Beschreibungen in etwa 5–15 s; englische Schrift im Bild wird sauber, deutsche nicht',
  'Editing by instruction, style transfer (Qwen-Image-Edit 2511), FLUX.2 [klein] 4B, Z-Image Turbo; MOSS-Image (text in images, positions) as a later download':
    'Bearbeiten nach Anweisung, Stil übertragen (Qwen-Image-Edit 2511), FLUX.2 [klein] 4B, Z-Image Turbo; MOSS-Image (Text im Bild, Positionen) als späterer Download',
  'Faces and objects in photos (vision)': 'Gesichter und Gegenstände in Fotos (vision)',
  'Text recognition in scans (OCR)': 'Texterkennung in Scans (OCR)',
  'Reads the text in scans and photos of pages on the CPU, about half a second per page (RapidOCR); a separate plugin from github.com/geonom/ai-serve-ocr':
    'Liest den Text in Scans und Fotos von Seiten auf dem Prozessor, etwa eine halbe Sekunde pro Seite (RapidOCR); ein eigenes Plugin von github.com/geonom/ai-serve-ocr',
  'AGPL-3.0 (plugin) / Apache-2.0 (RapidOCR, models)': 'AGPL-3.0 (Plugin) / Apache-2.0 (RapidOCR, Modelle)',
  'no GPU: reads scans on the CPU, the document model would be slow here': 'keine Grafikkarte: liest Scans auf dem Prozessor, das Dokumentmodell wäre hier langsam',
  'the document model reads pages on the GPU; add this for plain text any time': 'das Dokumentmodell liest Seiten auf der Grafikkarte; für reinen Text jederzeit dazunehmen',
  'Suggested for this computer': 'Vorschlag für diesen Rechner',
  'CPU only (minimal)': 'Nur CPU (minimal)',
  'The smallest set that runs without a graphics card: a small language model, speech output, transcription and text recognition. Images and cloned voices need a graphics card.':
    'Die kleinste Auswahl, die ohne Grafikkarte läuft: ein kleines Sprachmodell, Vorlesen, Abschreiben und Texterkennung. Bilder und geklonte Stimmen brauchen eine Grafikkarte.',
  'the smallest language model: answers ~26 tokens per second on a 6-core CPU': 'das kleinste Sprachmodell: antwortet auf einem 6-Kern-Prozessor mit etwa 26 Tokens pro Sekunde',
  'speech output on the CPU, about half a second per sentence': 'Vorlesen auf dem Prozessor, etwa eine halbe Sekunde pro Satz',
  'transcription through MLX': 'Abschreiben über MLX',
  'transcription on the GPU here': 'Abschreiben hier auf der Grafikkarte',
  'transcription with Whisper medium on the CPU, ~3x faster than real time': 'Abschreiben mit Whisper medium auf dem Prozessor, etwa 3-mal schneller als Echtzeit',
  'reads scans on the CPU, about half a second per page': 'liest Scans auf dem Prozessor, etwa eine halbe Sekunde pro Seite',
  'larger -- on the CPU the smallest one answers fastest': 'größer – auf dem Prozessor antwortet das kleinste am schnellsten',
  'needs a graphics card or a Mac to be quick -- not in the CPU-only set': 'braucht eine Grafikkarte oder einen Mac, um schnell zu sein – nicht in der Nur-CPU-Auswahl',
  'needs a graphics card -- not in the CPU-only set': 'braucht eine Grafikkarte – nicht in der Nur-CPU-Auswahl',
  'on the CPU about 3 minutes per image (768x768) -- tick it if that is fine': 'auf dem Prozessor etwa 3 Minuten pro Bild (768×768) – ankreuzen, wenn das reicht',
  'not in the minimal set -- add it any time': 'nicht in der minimalen Auswahl – jederzeit dazunehmen',
  'uses the Mac\'s graphics -- not in the CPU-only set': 'nutzt die Grafik des Macs – nicht in der Nur-CPU-Auswahl',
  'not in the CPU-only set': 'nicht in der Nur-CPU-Auswahl',
  'Finds faces (YuNet) and tells them apart (AuraFace), finds objects -- /v1/vision/analyze':
    'Findet Gesichter (YuNet) und unterscheidet sie (AuraFace), findet Gegenstände – /v1/vision/analyze',
  'only needed for face and object analysis -- add it any time':
    'nur für die Analyse von Gesichtern und Gegenständen nötig – lässt sich jederzeit ergänzen',
  'Z-Image runs on a Mac (tried on an M5 Pro), editing is untried there; Iris makes images from text faster':
    'Z-Image läuft auf einem Mac (erprobt auf einem M5 Pro), Bearbeiten ist dort unerprobt; Iris macht Bilder aus Text schneller',
  // licences with words in them (the names stay as they are)
  'Apache-2.0 (models), GPL-3.0 (ComfyUI)': 'Apache-2.0 (Modelle), GPL-3.0 (ComfyUI)',
  'Apache-2.0 / MIT (models)': 'Apache-2.0 / MIT (Modelle)',
  'Gemma Terms of Use (commercial use allowed)': 'Gemma-Nutzungsbedingungen (kommerzielle Nutzung erlaubt)',
  'MIT (plugin, voices) / GPL-3.0 (Piper, run as its own program)': 'MIT (Plugin, Stimmen) / GPL-3.0 (Piper, läuft als eigenes Programm)',
  'Language model Qwen4-35B-A3B through mote (experimental)': 'Sprachmodell Qwen4-35B-A3B über mote (experimentell)',
  'Apache-2.0 (Qwen4) / MIT (mote)': 'Apache-2.0 (Qwen4) / MIT (mote)',
  'mote calls itself an experiment -- tick it to try it': 'mote nennt sich selbst ein Experiment – zum Ausprobieren ankreuzen',
  'Z-Image Turbo, editing from up to four images (FLUX.2 [klein] 4B); Qwen-Image-Edit 2511 and MOSS-Image as later downloads':
    'Z-Image Turbo, Bearbeiten aus bis zu vier Bildern (FLUX.2 [klein] 4B); Qwen-Image-Edit 2511 und MOSS-Image als spätere Downloads',
};
// texts with figures in them: [pattern, German]
const DE_PATTERNS = [
  [/^Chat, texts, describing images -- (\w+), 4-bit; runs with llama\.cpp on a GPU, a Mac or the CPU$/,
    'Chat, Texte, Bilder beschreiben – $1, 4 Bit; läuft mit llama.cpp auf einer Grafikkarte, einem Mac oder dem Prozessor'],
  [/^Transcribes recordings \(WhisperX (large-v3-turbo\)|medium\) -- on the CPU); telling speakers apart with pyannote needs a Hugging Face token \(HF_TOKEN, see docs\/install.md\)(; without a token: MOSS-Transcribe or Nemotron from Downloads)?$/,
    (m, which, alt) => 'Schreibt Aufnahmen ab (WhisperX ' + (which.startsWith('medium') ? 'medium) – auf dem Prozessor' : 'large-v3-turbo)') +
      '; Sprecher zu trennen braucht für pyannote einen Hugging-Face-Schlüssel (HF_TOKEN, siehe docs/install.md)' +
      (alt ? '; ohne Schlüssel: MOSS-Transcribe oder Nemotron unter Downloads' : '')],
  [/^A larger language model that also reads images, on the Mac's GPU through mote \(Zig \+ Metal\); this Mac gets ([\w-]+); a separate plugin from github\.com\/[\w-]+\/ai-serve-mote$/,
    'Ein größeres Sprachmodell, das auch Bilder liest, auf der Grafik des Macs über mote (Zig + Metal); dieser Mac bekommt $1; ein eigenes Plugin von github.com/geonom/ai-serve-mote'],
  [/^fits in ([\d.]+) GB on the GPU -- the most capable one here$/, 'passt in $1 GB der Grafikkarte – das fähigste hier'],
  [/^fits in ([\d.]+) GB on the GPU; the 12B needs ~12 GB$/, 'passt in $1 GB der Grafikkarte; das 12B braucht etwa 12 GB'],
  [/^no GPU: on the CPU the smallest one answers fastest$/, 'keine Grafikkarte: auf dem Prozessor antwortet das kleinste am schnellsten'],
  [/^only ([\d.]+) GB on the GPU$/, 'nur $1 GB auf der Grafikkarte'],
  [/^the usual choice \(GPU memory not measured\)$/, 'die übliche Wahl (Grafikspeicher nicht gemessen)'],
  [/^the smaller one: only (\d+) GB free on the disk$/, 'das kleinere: nur $1 GB frei auf der Platte'],
  [/^another size fits this machine better$/, 'eine andere Größe passt besser zu diesem Rechner'],
  [/^very slow on the CPU -- better on a GPU or a Mac$/, 'sehr langsam auf dem Prozessor – besser mit Grafikkarte oder auf einem Mac'],
  [/^runs on the GPU(?: \(([\d.]+) GB on the GPU\))?$/, (m, g) => 'läuft auf der Grafikkarte' + (g ? ` (${g} GB)` : '')],
  [/^needs ~(\d+) GB on the GPU, ([\d.]+) GB on the GPU here$/, 'braucht etwa $1 GB auf der Grafikkarte, hier $2 GB'],
  [/^no GPU needed: fast on the CPU$/, 'keine Grafikkarte nötig: schnell auf dem Prozessor'],
  [/^Chatterbox needs ~5 GB on the GPU, ([\d.]+) GB on the GPU here; Piper runs on the CPU$/,
    'Chatterbox braucht etwa 5 GB auf der Grafikkarte, hier $1 GB; Piper läuft auf dem Prozessor'],
  [/^Chatterbox is suggested here \(cloned voices\); Piper can be added any time$/,
    'hier wird Chatterbox vorgeschlagen (geklonte Stimmen); Piper lässt sich jederzeit ergänzen'],
  [/^Whisper medium also runs on the CPU, slower$/, 'Whisper medium läuft auch auf dem Prozessor, langsamer'],
  [/^on a Mac through MLX$/, 'auf einem Mac über MLX'],
  [/^Transcribes recordings \(mlx-whisper large-v3-turbo on the Mac's GPU, new and not yet tried on a Mac; WhisperX medium on the CPU as the fallback\); telling speakers apart with pyannote needs a Hugging Face token \(HF_TOKEN, see docs\/install.md\)$/,
    'Transkribiert Aufnahmen (mlx-whisper large-v3-turbo auf der Grafik des Mac, neu und auf einem Mac noch nicht erprobt; WhisperX medium auf dem Prozessor als Ersatz); Sprecher zu trennen braucht für pyannote einen Hugging-Face-Schlüssel (HF_TOKEN, siehe docs/install.md)'],
  [/^both image editors fit \(([\d.]+) GB on the GPU\)$/, 'beide Bildbearbeiter passen ($1 GB auf der Grafikkarte)'],
  [/^the smaller editor \(FLUX\.2 \[klein\]\) fits in ([\d.]+) GB on the GPU; Qwen-Image-Edit wants ~12 GB$/,
    'der kleinere Bearbeiter (FLUX.2 [klein]) passt in $1 GB der Grafikkarte; Qwen-Image-Edit will etwa 12 GB'],
  [/^slow on a Mac, editing untried there$/, 'langsam auf einem Mac, Bearbeiten dort unerprobt'],
  [/^needs an NVIDIA GPU with ~8 GB(?:, ([\d.]+) GB on the GPU here)?$/,
    (m, g) => 'braucht eine NVIDIA-Grafikkarte mit etwa 8 GB' + (g ? `, hier ${g} GB` : '')],
  [/^too slow on the CPU$/, 'zu langsam auf dem Prozessor'],
  [/^fast on the CPU, leaves the (\d+) GB to the language model$/, 'schnell auf dem Prozessor, lässt die $1 GB dem Sprachmodell'],
  [/^with (\d+) GB of memory Chatterbox \(~3 GB through MLX\) would push the language model out -- Piper is suggested instead$/,
    'mit $1 GB Arbeitsspeicher würde Chatterbox (etwa 3 GB über MLX) das Sprachmodell verdrängen – deshalb wird Piper vorgeschlagen'],
  [/^fast images from text(?: \(([\d.]+) GB on the GPU\))?$/, (m, g) => 'schnelle Bilder aus Text' + (g ? ` (${g} GB auf der Grafikkarte)` : '')],
  [/^Z-Image in ComfyUI \(image editing\) already makes images from text$/, 'Z-Image in ComfyUI (Bildbearbeitung) macht schon Bilder aus Text'],
  [/^not enough disk space: (\d+) GB free, ~([\d.]+) GB needed after the rest \(and (\d+) GB kept free\)$/,
    'nicht genug Platz: $1 GB frei, nach dem Rest wären etwa $2 GB nötig (und $3 GB bleiben frei)'],
  [/^not on Windows yet$/, 'unter Windows noch nicht'],
  [/, no NVIDIA GPU/, ', keine NVIDIA-Grafikkarte'], [/, NVIDIA GPUs /, ', NVIDIA-Grafikkarten '], [/, NVIDIA GPU /, ', NVIDIA-Grafikkarte '],
  [/ \(Apple Silicon, ~(\d+) GB for the GPU\)/, ' (Apple Silicon, etwa $1 GB für die Grafik)'],
  [/ GB free$/, ' GB frei'],
];

let lang = 'en';
try { lang = localStorage.getItem('ai-serve-lang') || (navigator.language || '').slice(0, 2); } catch (e) { /* none */ }
if (lang !== 'de') lang = 'en';

function tx(text, vars) {
  let out = text;
  if (lang === 'de') {
    if (DE[text]) out = DE[text];
    else {
      for (const [re, de] of DE_PATTERNS) out = out.replace(re, de);
      out = out.replace(/(\d)\.(\d)/g, '$1,$2');   // 24.0 GB -> 24,0 GB
    }
  }
  for (const [k, v] of Object.entries(vars || {})) out = out.replace(`{${k}}`, v);
  return out;
}
const $ = (id) => document.getElementById(id);
const gb = (n) => (lang === 'de' ? String(n).replace('.', ',') : String(n));

let token = '';
const m = location.hash.match(/t=([A-Za-z0-9_-]+)/);
if (m) {
  token = m[1];
  try { sessionStorage.setItem('setup-token', token); } catch (e) { /* the page still works until reloaded */ }
  history.replaceState(null, '', location.pathname);
} else {
  try { token = sessionStorage.getItem('setup-token') || ''; } catch (e) { token = ''; }
}

async function api(path, body) {
  const opts = { headers: { 'X-Setup-Token': token } };
  if (body !== undefined) {
    opts.method = 'POST';
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

let state = null;
// owner 2026-12-12: the CPU-only profile -- the same small set on every machine, chosen with one click
let profile = 'recommended';
let built = false;
let ended = false;
let autoOpened = false;

function translateStatic() {
  document.documentElement.lang = lang;
  document.title = tx('Set up ai-serve');
  for (const el of document.querySelectorAll('[data-t]')) {
    if (el.dataset.en === undefined) el.dataset.en = el.textContent;   // the page's own text is the English one
    el.textContent = lang === 'de' && DE[el.dataset.t] ? DE[el.dataset.t] : el.dataset.en;
  }
  for (const b of document.querySelectorAll('[data-lang]')) b.classList.toggle('on', b.dataset.lang === lang);
}

function llmOffers() {
  const group = state.groups[0] || [];
  return state.offers.filter((o) => group.includes(o.id));
}

const pick = (o) => (profile === 'cpu' ? o.cpu : o.suggested);
const reason = (o) => (profile === 'cpu' ? o.cpu_why : o.why);

function useProfile(name) {
  profile = name;
  for (const p of ['recommended', 'cpu']) $('profile-' + p).classList.toggle('on', p === name);
  $('profile-note').hidden = name !== 'cpu';
  buildChoice();
}

function buildChoice() {
  const sel = $('llm');
  sel.replaceChildren();
  for (const o of llmOffers()) {
    const opt = document.createElement('option');
    opt.value = o.id;
    opt.textContent = `${o.label.replace(/^Language model /, '').replace(/ \(.*\)$/, '')} · ${gb(o.size_gb)} GB`;
    opt.disabled = !o.available;
    opt.selected = pick(o);
    sel.append(opt);
  }
  const none = document.createElement('option');
  none.value = '';
  none.textContent = tx('none');
  sel.append(none);
  const ul = $('offers');
  ul.replaceChildren();
  const group = state.groups[0] || [];
  for (const o of state.offers.filter((x) => !group.includes(x.id))) {
    const li = document.createElement('li');
    li.classList.toggle('off', !o.available);
    const label = document.createElement('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.value = o.id;
    box.checked = pick(o);
    box.disabled = !o.available;
    box.addEventListener('change', showTotal);
    const name = document.createElement('span');
    name.textContent = tx(o.label);
    const size = document.createElement('span');
    size.className = 'size';
    size.textContent = `${gb(o.size_gb)} GB`;
    label.append(box, name, size);
    const what = document.createElement('p');
    what.className = 'sub';
    what.textContent = tx(o.what);
    const why = document.createElement('p');
    why.className = 'sub';
    why.textContent = `${pick(o) ? '→ ' : ''}${tx(reason(o))} · ${tx('licence {l}', { l: (lang === 'de' && DE[o.license]) || o.license })}`;
    li.append(label, what, why);
    ul.append(li);
  }
  sel.onchange = showTotal;
  showTotal();
}

function chosen() {
  const ids = [...document.querySelectorAll('#offers input:checked')].map((b) => b.value);
  if ($('llm').value) ids.unshift($('llm').value);
  return ids;
}

function showTotal() {
  const llm = state.offers.find((o) => o.id === $('llm').value);
  $('llm-why').textContent = llm ? tx(reason(llm)) : '';
  const ids = chosen();
  const total = state.offers.filter((o) => ids.includes(o.id)).reduce((s, o) => s + o.size_gb, 0);
  if (!ids.length) {
    $('total').textContent = tx('Only ai-serve itself and llama.cpp (about 0.5 GB).');
    return;
  }
  let text = tx('Together about {n} GB, {free} GB free on the disk.', { n: gb(Math.round(total * 10) / 10), free: gb(Math.round(state.disk_free_gb)) });
  if (state.disk_free_gb && total > state.disk_free_gb - state.reserve_gb) text += ' ' + tx('That is more than fits ({keep} GB should stay free).', { keep: state.reserve_gb });
  $('total').textContent = text;
}

function since(sec) {
  const m = Math.floor(sec / 60);
  return m ? `${m}:${String(sec % 60).padStart(2, '0')} min` : `${sec} s`;
}
const gb1 = (bytes) => gb(Math.round(bytes / 1e8) / 10);

// the time left at the running step's pace: for this step, and with the sizes of the steps still waiting
function timeLeft(j, bar) {
  const secs = j.elapsed || 0;
  if (!bar || secs < 15 || bar.done <= 0) return '';
  const rate = bar.done / secs;
  const here = Math.max(0, bar.total - bar.done) / rate;
  const waiting = (j.steps || []).filter((s) => s.state === 'wait').reduce((n, s) => n + (s.gb || 0) * 1e9, 0) / rate;
  const words = (s) => (s < 60 ? tx('less than a minute') : tx('about {n} min', { n: Math.round(s / 60) }));
  return waiting > 60 ? tx('{a} left here, {b} in all', { a: words(here), b: words(here + waiting) })
    : tx('{a} left', { a: words(here) });
}

// every step of the plan with its state; the running one with a bar (measured, or estimated from what lands on the
// disk for a plugin's own downloads; else one that only shows it moves), how long it runs and its last message
function showWork() {
  const j = state.job;
  const running = j.state === 'running';
  $('position').textContent = running && j.position ? tx('Step {n} of {total}', { n: j.position[0], total: j.position[1] }) : '';
  const steps = $('steps');
  steps.replaceChildren();
  for (const s of j.steps || []) {
    const li = document.createElement('li');
    li.className = s.state === 'now' && !running ? 'done' : s.state;
    const icon = document.createElement('span');
    icon.className = 'icon';
    icon.setAttribute('aria-hidden', 'true');
    const name = document.createElement('span');
    name.textContent = tx(s.label);
    li.append(icon, name);
    if (s.state === 'failed') {
      const note = document.createElement('span');
      note.className = 'muted';
      note.textContent = ' · ' + tx('not set up');
      li.append(note);
    }
    if (s.state === 'now' && running) {
      const box = document.createElement('div');
      box.className = 'now-box';
      const bar = j.bar && j.bar.total ? j.bar : null;
      const track = document.createElement('div');
      track.className = bar ? 'track' : 'track busy';
      const fill = document.createElement('div');
      fill.className = 'fill';
      if (bar) fill.style.width = `${Math.min(100, (bar.done * 100) / bar.total)}%`;
      track.append(fill);
      const meta = document.createElement('p');
      meta.className = 'meta muted';
      let text = '';
      if (bar && bar.estimated) text = tx('about {done} of {total} GB so far', { done: gb1(bar.done), total: gb1(bar.total) });
      // not `>> 20`: JavaScript shifts 32-bit numbers, 6.7 GB came out as "-1787 MB" (owner's Mac test)
      else if (bar) text = `${bar.label} · ${tx('{done} of {total} MB', { done: Math.floor(bar.done / 1048576), total: Math.floor(bar.total / 1048576) })}`;
      text += (text ? ' · ' : '') + tx('running for {t}', { t: since(j.elapsed || 0) });
      const left = timeLeft(j, bar);
      if (left) text += ' · ' + left;
      meta.textContent = text;
      box.append(track, meta);
      if (j.last) {
        const last = document.createElement('p');
        last.className = 'last muted';
        last.textContent = j.last;
        box.append(last);
      }
      li.append(box);
    }
    steps.append(li);
  }
  $('failed').hidden = j.state !== 'failed';
  $('retry-row').hidden = j.state !== 'failed';
  if (j.state === 'failed') $('failed').textContent = tx('Setup failed: {e}', { e: j.error });
  const log = $('log');
  const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
  log.textContent = j.log.join('\n');
  if (atEnd) log.scrollTop = log.scrollHeight;
}

let showingChoice = true;

function render() {
  translateStatic();
  if (!state) return;
  $('machine').textContent = tx('This computer: {m}', { m: tx(state.machine) });
  const j = state.job.state;
  if (!built) {
    $('profile-recommended').onclick = () => useProfile('recommended');
    $('profile-cpu').onclick = () => useProfile('cpu');
    buildChoice();
    built = true;
  }
  if (j === 'running') showingChoice = false;
  $('choose').hidden = !(showingChoice && (j === 'idle' || j === 'failed'));
  $('work').hidden = !$('choose').hidden || j === 'done';
  $('done').hidden = j !== 'done';
  $('go').disabled = j === 'running';
  if (!$('work').hidden) showWork();
  if (j === 'done' && state.gateway.running && !autoOpened) {   // done: the dashboard opens by itself
    autoOpened = true;
    setTimeout(openDashboard, 1500);
  }
}

async function poll() {
  if (ended) return;
  try {
    state = await api('/api/state');
    $('problem').hidden = true;
  } catch (e) {
    $('problem').hidden = false;
    $('problem').textContent = /token/.test(e.message) ? tx('The setup page lost its key. Start the setup again.')
      : (state ? tx('The setup has ended. You can close this tab.') : tx('Waiting for the setup …'));
  }
  render();
  setTimeout(poll, state && state.job.state === 'running' ? 700 : 2000);
}

$('go').addEventListener('click', async () => {
  $('go').disabled = true;
  try {
    await api('/api/install', { offers: chosen() });
    showingChoice = false;
  } catch (e) {
    $('problem').hidden = false;
    $('problem').textContent = e.message;
    $('go').disabled = false;
  }
});
$('retry').addEventListener('click', () => { showingChoice = true; render(); });
// the dashboard in this page's language (it can't read this page's choice: another address, another storage)
async function openDashboard() {
  const url = state.gateway.url;
  try { await api('/api/finish', {}); } catch (e) { /* the dashboard opens anyway */ }
  ended = true;
  location.href = url + (url.includes('?') ? '&' : '?') + 'lang=' + lang;
}
$('open').addEventListener('click', openDashboard);
for (const b of document.querySelectorAll('[data-lang]')) {
  b.addEventListener('click', () => {
    lang = b.dataset.lang;
    try { localStorage.setItem('ai-serve-lang', lang); } catch (e) { /* only this visit */ }
    built = false;
    render();
  });
}
translateStatic();
poll();
