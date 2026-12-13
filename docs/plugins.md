# Plugins: optional capabilities for the gateway

The gateway's core is small: llama.cpp model management, the GPU manager, the model catalogs, access rules and
Apps & Services. Everything else -- images, video, music, speech, transcription, documents, translation, moderation, 3D, agent tools,
realtime conversation, other model servers -- comes from **plugins**: apps that tell the gateway what they provide. Without any plugin, ai-serve still
runs (chat, embeddings, rerank, document reading through llama.cpp); a plugin adds a capability, removing it takes
the capability away. Nothing of a plugin is built into the gateway.

Rules (checked, tested): `backend/plugins/contracts.py`, `tests/unit/test_plugin_contracts.py`.

## Where plugins live

The main repository holds the gateway, the installer and the Playground; **every plugin has a repository of its
own** (owner, 2026-12-03): `github.com/geonom/ai-serve-<kind>` for the official ones (tts, stt, image, sd, vision,
piper, strata), anywhere for yours. A plugin has its own versions, its own CI and its own licence, and talks to the
gateway only through the contract in `docs/contracts/plugins.md`. ai-serve finds a plugin by its manifest in a folder
under `SERVICE_ROOTS`, however it got there; the list of plugins installable with a click is described under
"Installable plugins" below.

## Declaring a plugin

A plugin is an ordinary app (`docs/service-manifest.md`) whose `llama-serve.service.json` has a `provides` block:

```json
{
  "id": "image-serve",
  "name": "Bilder",
  "command": ["./run.sh"],
  "port": 8070,
  "match": ["image_serve"],
  "ui": false,
  "provides": {
    "image": {
      "catalog": "/v1/images/models",
      "generate": "/v1/images/generations",
      "edit": "/v1/images/edits",
      "cancel": "/v1/images/cancel",
      "gpu": "shared"
    }
  }
}
```

- **capability**: `llm`, `image`, `video`, `audio`, `tts`, `stt`, `documents`, `translate`, `moderation`,
  `model3d`, `vision`, `tools`, `realtime`, `advice` or `assistant` (below). One app may provide several.
- **endpoints**: plain paths on the app's own port. The gateway only ever calls
  `http://127.0.0.1:<port><path>` -- no hosts, queries, `..` or `//` are accepted, so a manifest can't point the
  gateway anywhere else.
- **gpu**: `none` (default), `shared` (the plugin asks the GPU manager before it loads anything, see below) or
  `exclusive` (owns every GPU while it runs, e.g. a model split across all cards; nothing else gets GPU memory then).
  `tools` never take a GPU of their own.
- The gateway starts a plugin on demand (through Apps & Services) when its capability is needed and it isn't
  running; a plugin that is down makes its capability report "not available" with a reason -- it is never fatal.

## Standard first (for apps and plugins)

Owner, 2026-10-21: the Playground -- and every extension -- should also work with a standard Ollama or LM Studio.
So:
- **Apps** talk the standard OpenAI API first (`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/…`,
  `/v1/images/…`) and treat ai-serve's additions (`/v1/llm/models`, `/v1/audio/models`, `/v1/images/models`,
  `/api/…`) as optional: when one answers 404, fall back to the standard call or show that page as "needs ai-serve"
  instead of failing. Make the server URL configurable and send an optional Bearer key. Reference: the Playground
  (`apps/playground/playground/backends.py`, `/sw/backend`).
- **Plugins** speak standard APIs wherever one exists (`llm` = OpenAI; `moderation` = OpenAI moderations), so a
  standard server can be one without an adapter -- see "A standard server without an app" below.

## Catalogs: "what can you do?"

Every capability has a catalog. The gateway asks every plugin of a capability, checks each entry,
tags it with the plugin's id and merges them into its own lists. Requests name an entry's `id`; the gateway sends
them to the plugin that listed it.

Every entry has these fields (more per capability, below):

| field | meaning |
|---|---|
| `id` | lowercase letters, digits, `.`, `_`, `-` (max 64). Global: if two plugins list the same id, the plugin whose own id sorts first keeps it, the other entry is ignored and reported |
| `label`, `description` | shown to people (trimmed, length-limited) |
| `available` | installed and usable right now (`true`), else listed but greyed out |
| `license` | e.g. `Apache-2.0`, `CC-BY-NC-4.0` |
| `commercial_use` | `true` / `false` -- anything else counts as unknown. Matters when people use ai-serve for work |
| `default` | the plugin's suggestion for its capability |
| `aliases` | older names that should still resolve to this entry |

Unknown fields are dropped; at most 500 entries per plugin; a catalog that isn't JSON of the expected shape counts
as an error for that plugin only.

## Long work: jobs

One pattern for everything that takes longer than a request should wait (video, music, documents, 3D; optional
for images, speech and transcription). The capability declares `jobs: "/v1/<thing>/jobs"`:

- `POST {jobs}` with the capability's request body → **202** `{"id": "…", "status": "queued"}` -- only after the
  GPU question ("GPU: asking before loading"): no room is **507** right there, never an accepted job that fails later
- `GET {jobs}/{id}` → `{"id", "status": queued | running | done | failed | cancelled, "progress": 0..1 | null,
  "message", "error", "result"}`
- `POST {jobs}/{id}/cancel` → the status (cancelled, or done if it was too late)
- `result`: `{"files": [{"name", "type", "url"}], "text"?, "data"?}` -- `url` is a **path on the plugin**
  (`/v1/video/jobs/<id>/files/out.mp4`); the gateway fetches it from there and hands it on, so a plugin can't send
  anyone elsewhere.

Job ids: letters, digits, `_`, `-` (max 64). A plugin keeps finished jobs long enough to be fetched (an hour or
more) and never deletes people's results on its own.

## The capabilities

### llm -- another OpenAI-compatible server (MLX, vLLM, Ollama, Strata …)

`{"llm": {"openai": "/v1", "load": "/plugin/load", "sparse": "/v1/sparse", "gpu": "exclusive"}}` (`openai` ends in
`/v1`). Catalog = `GET {openai}/models` (`{"data": [{"id", "kind"?, "label"?, "context_length"?, "thinking"?,
"vision"?, "aliases"?}]}`, `kind` chat | embedding | rerank | sparse, default chat) -- answer it **without loading
the model** (the gateway asks whenever it lists models). Requests name an id or an alias (case-insensitive; the
basename of a path counts); the gateway sends `model: <id>`. Optional `load`: `POST {"model"}` → answer once it
serves (`/api/start` uses it; without one the first request loads). The gateway lists these
next to its own llama.cpp models and forwards `/v1/chat/completions` (streamed or not), `/v1/embeddings` and
`/v1/rerank` for those ids to `{openai}/…`; errors keep their status and message. Optional `sparse`:
`POST {"model", "input": [text]}` → `{"data": [{"index", "indices": [int], "values": [float]}]}` (lexical weights,
e.g. bge-m3's, which llama.cpp doesn't return).

**A standard server without an app** (Ollama, LM Studio, llama-server, vLLM … that the owner already runs): no
manifest needed -- the dashboard (*Compute & models → More model servers*) adds it by **port** (loopback only,
never a host; `GET/PUT/DELETE /api/model-servers[/{id}]`, stored in gitignored `model_servers.json`, rules in
`backend/plugins/external.py`). Ollama (11434) and LM Studio (1234) are offered when something answers on their
usual ports. It becomes an `llm` plugin with `openai` only: its `/v1/models` is the catalog (ids as the server names
them -- `llama3.2:3b`, `qwen/qwen3-8b`; kind guessed from the name when not given), requests are routed to it, it is
never started, stopped or unloaded by ai-serve and has no GPU in the GPU manager's books (its memory counts as
"other programs"). An app with a manifest on the same port or id wins over an entry.

### image -- generating, editing and image tools

- `catalog` → `{"data": [entry]}` with `tasks` (`generate`, `edit`, `style`, `inpaint`, `upscale`,
  `remove_background`, `segment`), `aspect_ratios`, `steps` `{default, adjustable, max}`, `text_in_image`, `layout`,
  `max_images` (input images for `edit`; default 1, 0 for generate-only models), `media` (what its prompt enhancer
  takes as `medium`).
- `generate`: the OpenAI images body plus the gateway's extensions (`aspect_ratio`, `steps`, `seed`, `layout`, and
  `medium` + `brief` for a model whose row lists `media`: the plugin's prompt enhancer builds the layout and answers
  it as `layout` next to `data`);
  answers `{"created", "data": [{"b64_json"}]}`. Header `X-Request-Id` identifies the job for `cancel`.
- `edit`: `multipart/form-data` like OpenAI's `/v1/images/edits` (`image`, `prompt`, `model`, `seed`; a `task`
  field for upscale / remove_background / segment / inpaint with `mask`; `remove_background` takes no `prompt` and
  answers the image as a PNG with alpha -- image-serve's `birefnet`). Several images: `image` repeated (the gateway
  also takes OpenAI's `image[]`), in prompt order "picture 1, 2 …", at most the entry's `max_images`; `aspect_ratio`
  = the output's shape (one of the entry's `aspect_ratios`, else the first image's).
- `cancel`: `POST {"request_id"}`. Optional `jobs` for slow models.
- `loras` (optional, 2026-12-11): `GET` → `{"data": [{"name", "models"?, "base_model"?, "description"?,
  "trigger_words"?, "recommended_strength"?}]}`, `?model=<id>` = only those made for it (`models`: the catalog ids
  it fits). `generate` then takes `loras: [{"name", "strength"}]` (strength -2..2, default 1, at most 4) and `edit`
  the same list as JSON text in a `loras` field, for entries with `loras: true`; the plugin refuses a name it doesn't
  list (400) -- nothing else may reach its loader. The gateway's `GET /v1/images/loras` merges the plugins' listings
  (`provider` added) and refuses `loras` for a model whose row doesn't say `loras: true`.

### video -- text to video, picture to video

`{"video": {"catalog": "/v1/video/models", "jobs": "/v1/video/jobs"}}` (both required).

- `catalog` entries add `tasks` (`text_to_video`, `image_to_video`, `video_to_video`), `min_seconds`, `max_seconds`,
  `default_seconds`, `resolutions` (`"1024x576"`; the first is the default), `fps`, `audio` (true: the video comes
  with sound), `sage_attention` (true/false: switchable per job, the value is its default; leave it out when not
  offered), `loras` (file names a job may name), `steps` `{default, min, max, adjustable}` (leave it out when the
  plugin fixes the steps) and `prompt_guide` (whose prompt rules the gateway's prompt writer follows for this model;
  known: `ltx-2`, `wan-2.2`; `GET /v1/video/prompt/options` → `guides`). Mark one model per task `default: true`.
- `jobs` body: `{"model", "prompt", "image_base64"? (start picture), "seconds"?, "resolution"?, "seed"?,
  "negative_prompt"?, "lora"?, "lora_strength"?, "sage_attention"?, "steps"?}` -- check everything against the
  model's row and answer 400 with the reason; result files are videos (`video/mp4`).

The gateway: `GET /v1/video/models?task=text_to_video|image_to_video|all`, `POST /v1/video/jobs` (`model` or `task`;
without either, a start picture means image_to_video; 202 with a gateway job id `<plugin>.<plugin's id>`),
`GET /v1/video/jobs/{id}`, `POST /v1/video/jobs/{id}/cancel`, `GET /v1/video/jobs/{id}/files/{name}` (fetched from
the plugin, only below its `jobs` path). Plus a **prompt writer** that needs nothing from the plugin but the
`prompt_guide`: `POST /v1/video/prompt` turns a short idea (+ camera / look settings from
`GET /v1/video/prompt/options`, optional start picture) into a detailed prompt with a chat model -- a proposal the
caller shows and may edit before sending it to `/v1/video/jobs`. Details: [API.md](API.md) §16.

### audio -- music and sound effects

`catalog` entries add `tasks` (`music`, `sound`), `max_seconds`, optionally `min_seconds`, `default_seconds` and
`lyrics` (true: the model sings given lyrics). `jobs` body: `{"model", "prompt", "lyrics"?, "seconds"?, "seed"?}` plus
the model's own extras (image-serve: `enhance`, `bpm`, `language`, `keyscale`, `timesignature`); result files are
audio. The gateway: `GET /v1/audio/models?task=music|sound|all`, `POST /v1/audio/jobs` (`model` or `task`; 202 with a
gateway job id `<plugin>.<plugin's id>`), `GET /v1/audio/jobs/{id}`, `POST /v1/audio/jobs/{id}/cancel`,
`GET /v1/audio/jobs/{id}/files/{name}` (fetched from the plugin, only below its `jobs` path).

### tts -- speech

- `catalog` → `{"engines": [entry]}` with `languages`, `params` and `modes` (what each mode needs -- the format
  tts-serve uses, see its provider manifests).
- `generate`: tts-serve's request (`engine, text, language, variant, instruct, speaker, ref_audio_base64, ref_text,
  params, keep_alive, response_format`); answers audio. Optional `unload`, `status`, `jobs` (long texts).
- Several `tts` plugins at once: their engines are merged into one list (a duplicate engine id stays with the plugin
  whose id sorts first, the other is reported); every request goes to the plugin that lists its engine. The default
  engine is `DEFAULT_TTS_ENGINE`, else the first installed plugin default in plugin-id order.
- A complete, small example to copy (MIT): [ai-serve-piper](https://github.com/geonom/ai-serve-piper) -- manifest,
  catalog, generate, status, downloads with sha256, tests, CI.

### stt -- transcription

- `catalog` → `{"engines": [entry]}` with `outputs` and `fields` -- the options as plain form fields (`name`,
  `type` bool | choice | int | language | list, `show_if` …).
- Several `stt` plugins at once, like `tts`: engines merged (a duplicate id stays with the plugin that sorts first), a
  transcription goes to the plugin that lists its `engine`, a live session stays with the plugin that started it
  (`live/start` answers its `session_id`). Default: `DEFAULT_STT_ENGINE`, else the first available plugin default.
- `transcribe`: stt-serve's request (audio as base64, the fields above); answers transcript + segments. Optional
  `live` (`{live}/start|chunk|poll|stop|settings|sessions`, stt-serve's live sessions), `jobs` (long recordings).

### documents -- reading documents (OCR, extraction)

`catalog` entries add `modes` (e.g. `markdown`, `structured`) and `inputs` (`image`, `pdf`, `epub`, `docx`,
`html`, `text`). `jobs` body: `{"model", "files_base64": [..], "mode", "template"?, "instructions"?}`; result
`text` (markdown/plain) and/or `data` (structured) and per-page details in `data.pages`.

### ocr -- plain text from page images (on the CPU)

`catalog` (`data`: `id`, `label`, `available`, `languages`) and `recognize`: `POST {"images_base64": [...]}` (page
images -- PNG, JPEG, WebP, TIFF, BMP, GIF; the gateway renders PDFs first) -> `{"pages": [{"text", "lines"?}]}`, one
per image in order; `lines` [{`text`, `box`, `score`}] optional. `gpu` is always `none`. ai-serve's `/api/ocr` takes
it with `engine: "text"`, and by itself for modes `content`/`markdown` when the machine has no GPU
(`backend/plugins/ocr.py`); structured extraction stays with the model. First plugin: ai-serve-ocr (RapidOCR,
2026-12-12, ~0.5 s per page on a Ryzen 5 5600X).

### translate

`catalog` entries add `languages`. `translate`: `POST {"model", "text": str | [str], "source"?, "target"}` →
`{"translations": [str]}`.

### moderation -- safety checks

`catalog` entries add `categories`. `moderate`: the OpenAI moderations shape (`{"model", "input"}` →
`{"results": [{"flagged", "categories", "category_scores"}]}`).

### model3d -- 3D models

`catalog` entries add `tasks` (`text_to_3d`, `image_to_3d`) and `formats` (`glb`, `gltf`, `obj`, `ply`, `stl`,
`usdz`). `jobs` body: `{"model", "prompt"?, "image_base64"?, "format"?, "seed"?}`; result files are models.

### vision -- faces and objects in images

`{"vision": {"catalog": "/v1/vision/models", "analyze": "/v1/vision/analyze", ...}}`. `catalog` entries add `tasks`
(`faces`, `objects`), `max_images` per call, `open_vocabulary` (objects by free-text labels) and, for face models,
`embedding` `{model, dim, metric, thresholds: {maybe, likely}}` -- `model` names the vector space: vectors of
different models or versions are never comparable, so apps store it next to each vector and re-embed when it
changes. `analyze`: multipart `image` (repeated), `model`, `tasks` (comma-separated, only ones the model lists),
`embed`, `labels`; answer `{"images": [{"width", "height", "faces"?: [...], "objects"?: [...], "error"?}]}`, one row
per image in order. Faces: `{"box": [x, y, w, h], "landmarks": [[x, y] x 5], "score", "quality", "embedding"?}`
in pixels of the image after its EXIF rotation; objects: `{"label", "box", "score"}`. The gateway's
`/v1/vision/analyze` takes `tasks` = faces | objects | both and sends each task to its model (`face_model`,
`object_model`, else the default for it), one call when one model does both. **Images and embeddings are
biometric data:** a vision plugin never stores or logs them.

### tools -- tools for agents (MCP)

`{"tools": {"mcp": "/mcp"}}`: an MCP server over streamable HTTP. Its `tools/list` answer is the catalog
(`name` → id, `title`, `description`, `inputSchema`) plus a field ai-serve adds: **`risk`** -- `read` (looks
things up), `write` (changes the plugin's own data), `external` (reaches the internet or other services),
`execute` (runs code / changes the machine). A tool without a risk counts as `execute`. A tool with `"confirm": "always"` (added 2026-12-10, e.g. sending mail) waits for a person's yes on every call, even when the owner set it to run on its own. A tool with `"personal": true` (added 2026-12-11) reads the owner's own data -- mail, notes, files, calendar -- and says what in `"reads"` (a few words, e.g. "your Nextcloud notes"); a plugin may set it per its own settings. The dashboard shows such tools under *Your data*, apart from abilities, and agents through `/v1/tools/mcp` (Claude Code and the like, whose model usually runs at an outside service) neither see nor run them unless the owner switches `personal_outside` on (`PUT /api/tools/policy {"personal_outside": true}`). The assistant and apps on `/v1/tools/call` use ai-serve's own models and get them as the owner set each tool. The owner decides which
tools models may call; nothing is enabled just because a plugin offers it.

The gateway's side, the **tool hub** (2026-12-10; `backend/plugins/tools.py`, rules `tool_rules.py` with the threat
model, routes `routers/tools.py`): `GET /v1/tools` lists every tool with the owner's mode -- `off` (default), `ask`
(each call waits for the person's yes), `auto`. Switching a tool on (`PUT /api/tools/policy {"tools": {name: mode}}`,
owner at home only; file `tool_policy.json`) gives `read`/`write` tools `auto` and `external`/`execute` ones `ask`
unless the owner picks otherwise. `POST /v1/tools/call {"name", "arguments"}` runs a tool or answers 202 with a
confirmation; the person answers `POST /v1/tools/confirmations/{id} {"allow": bool}` -- a yes runs exactly the
stored arguments, once. Confirmations belong to the person they were asked for (the person an app names, else the
owner), lapse after 10 minutes, at most 20 open per person. Agents use `/v1/tools/mcp` (only tools not `off`; no way
to confirm through it -- `hub_confirmation_status` only reads the state). The hub talks to a plugin with a fresh MCP
session per call (initialize, notifications/initialized, the request) and accepts JSON or SSE answers; only text
content passes on, capped at 200 000 characters, arguments at 64 KB.

**Files a tool fetched** (2026-12-11, first: ai-serve-web's `fetch_file`): bytes never go through a result. The plugin
declares `{"tools": {"mcp": "/mcp", "files": "/files"}}`, keeps the file and names it in `structuredContent` as
`file: {"id": <20-64 of [A-Za-z0-9_-]>}`; the hub adds `file.url` = `/v1/tools/files/<plugin>/<id>`, where the
gateway fetches `GET {files}/<id>` from the plugin and passes it on only when it is `image/jpeg|png|gif|webp`,
`application/pdf` or an office document (`.docx .xlsx .pptx .odt .ods .odp` by their standard types, since
2026-12-11), its first bytes match the type, and at most 25 MB (else 502), as an attachment with `nosniff`.

### assistant -- a personal assistant for apps

`{"assistant": {"jobs": "/api/v1/jobs"}}` (2026-12-10, first plugin: ai-serve-assistant; never a GPU of its own --
it uses the gateway's models and tools). `POST {jobs}` `{goal, files?: [{name, data_base64}], confirm_plan?}` ->
202 `{id}`; `GET {jobs}/{id}` answers the job contract with `result.text` (the assistant's answer), `result.files`
(below `{jobs}/{id}/`) and `result.data`; `POST {jobs}/{id}/cancel`. While a job waits for a person (a larger plan
without `confirm_plan`, or a tool that asks first) its status stays `running` and `message` says what it waits for.
The gateway's side: `/v1/assistant/jobs` (`backend/routers/assistant_jobs.py`), the first `assistant` plugin answers.

### advice -- which language model for what

`{"advice": {"catalog": "/v1/advice/catalog", "recommend": "/v1/advice/recommend"}}` (first plugin: model-bench,
which ranks from its own benchmark measurements). `catalog` entries are the **domains** it can rank for and add
`kind` (`use_case` | `dimension`), `dimensions` and `languages` (prompt languages with data). `recommend`:
`POST {"domain" | "weights": {dimension: weight}, "language"?, "ctx"?, "gpus"?: [name parts], "min_gen_tps"?,
"min_prefill_tps"?, "max_vram_mb"?, "models"?: [ids], "include_thin"?, "limit"?}` →
`{"domain", "language", "ctx", "models": [...], "excluded": [{"id", "score", "reason"}], "notes", "source",
"data_as_of"}`; each model: `id` (the GGUF/model id the gateway serves), `rank`, `tier` (same tier = about equally
good), `score` 0..1, `coverage`, `reliable` (enough trials and templates), `dimensions` {dim: {score, ci, n,
templates, templates_total}}, `speed` [{gpu, ctx, covers_ctx, gen_tps, gen_n, prefill_tps, prefill_n}] (measured
medians), `memory` {vram_mb, gpu, ctx, covers_ctx, n} (measured peak, `null` when not measured -- never a formula),
`file_mb`, `warnings`. The gateway checks it field by field (`normalize_recommendation`).

The gateway's side, for everyone (`backend/plugins/advice.py`, `routers/advice.py`):
- `GET /v1/llm/advice/domains` -- every advice plugin's domains, with `provider`.
- `POST /v1/llm/advice/recommend` -- the request above plus `installed_only` (default `true`: only models this
  machine can serve, from `/v1/llm/models`); each model comes back with `where` and `loaded`.
- `POST /v1/llm/advice/ask` `{"question", "model"?, "limit"?}` -- a question in words: a chat model
  (`DEFAULT_CHAT_MODEL` unless named) turns it into a request (JSON schema over the domain ids), the plugin ranks,
  the model words the answer from those rows only. Returns `answer` plus the `request` and `recommendation` it
  used, so each number can be checked.
- `/v1/llm/advice/mcp` -- an MCP server (streamable HTTP, JSON answers, no server push) for agents, tools
  `list_model_domains` and `recommend_models` (both `risk: read`). Claude Code:
  `claude mcp add --transport http model-advice http://127.0.0.1:8030/v1/llm/advice/mcp`.

### realtime -- talking with a model

`catalog` entries add `voices` and `languages`. `realtime`: a WebSocket path speaking an OpenAI-Realtime-like
protocol (audio in, audio + text out, interruptions). The gateway passes the connection through after its access
check.

## GPU: asking before loading

A plugin with `gpu: shared` asks before it loads a model:
`POST /api/coordination/gpu-preflight {"purpose", "need_mb", "gpu"?, "current_gpu"?, "movable"?, "plugin"?}` → `{gpu, mode,
granted, free_mb, reservation_id, hold_s, reason}`. Rules (2026-10-24, after Whisper ran out of memory because it
announced too little, always asked for GPU 0 and gave its reservation back before its first transcription):
- **Leave out `gpu`**: the manager picks one with room (`gpu` in the answer, `mode` start / stay / move) and may unload
  idle models of any kind for it. Start the worker on that GPU (e.g. `CUDA_VISIBLE_DEVICES`).
- **Send `plugin`** (your manifest id): the manager may unload your own idle models for the request, but never stops
  your process to make room for you -- without it, a last-round "stop idle plugin processes" can hit the asker itself.
- **A no is 507** with the reason as `detail` -- never load anyway. Either fall back (e.g. the CPU) or answer 507
  yourself, so the caller retries; the gateway never queues.
- **`purpose` names what is loaded** (`stt:whisperx:medium`, `tts:cosyvoice`, `llm:<file>@<ctx>`): the manager learns
  each purpose's real peak (what the confirmed process grew by) and reserves at least that + 10 % next time, so
  `need_mb` only has to be in the right range (learned values: `gpu_needs.json`).
- A grant is held a few seconds: confirm it with the process that will use the memory
  (`POST /api/coordination/reservations/{id}/confirm {"pid"}`; what that process already holds is its baseline)
  and **release it after the first use** -- the first transcription, image, utterance -- not right after loading
  (`DELETE /api/coordination/reservations/{id}`). Unreleased, it ends when the process exits or after 2 minutes.
- **Out of memory while working**: free what you hold, ask again (the manager may now unload an idle model or pick the
  other GPU), retry once; out of memory again -> 507 ("try again"), never a bare 500.
- Report `last_used` per worker in `status`: the least recently used idle model is unloaded first. A `gpu: exclusive` plugin asks `POST /api/coordination/gpu-exclusive {"purpose"}` → `{granted,
reservation_ids, unloaded, reason}` before it starts its server and confirms every id with that server's PID: it then
has every GPU for as long as that process lives. Its `status.workers` name that process (and only while it runs --
an exclusive plugin without workers holds nothing); it is never unloaded automatically, only by `release` (from the
dashboard, `/api/stop` on its port, `unload_all`).

## Status, release, logs (every capability)

- `status` → `{"busy": bool, "ready": bool (serving now without loading first; missing = true), "facts": [{"label", "value"} | "text"], "workers": [{"id", "label", "pid", "loaded",
  "busy", "last_used", "gpu"}], "domain"?, "overview"?}`. `workers` are the processes holding models: the GPU manager
  attributes memory by their `pid` (incl. children) and lists them as `<plugin>:<worker>`. A status that can't be
  read counts as busy -- nothing of that plugin is touched. `domain`/`overview`: a plugin's own public name and page, shown to the
  owner.
- `release`: `POST {"worker"?, "gpu"?, "force"?}` → `{"released": [worker ids]}`; one worker, or every idle one
  (on that GPU). **409** while busy unless `force` -- the GPU manager never forces.
- `logs`: `GET ?tail=N` → `{"logs": "text"}`.

## Notices for the person (every capability, optional)

A plugin that sometimes needs the person -- a yes, a finished job they waited for, a problem only they can fix --
declares `"notices": "/notices"`. ai-serve asks it there while it runs (it never starts a plugin for this) and may
show what it says as a system notification through the menu bar icon; the owner decides in *Access & API ->
Notices* whether notices show at all, which kinds, and from which plugins.

- `notices` → `{"notices": [{"key", "kind", "text", "count"?, "since"?}]}` -- what is true **now**: a notice stays while the
  plugin lists it and goes when it doesn't any more. `key`: stable while the cause lasts (letters, digits, `.`, `_`,
  `:`, `-`, at most 80). `kind`: `needs_you` | `done` | `problem`. `text`: one line, at most 160 characters; links and
  control characters are removed. `count` (problems): how often it happened -- a problem pops up only from the
  second time. `since`: when it came about (Unix time); without it, the time ai-serve first saw it (it asks only
  while the icon or the dashboard runs).
- At most 5 notices per plugin. Each plugin pops up at most once a minute for `needs_you` and once in ten minutes for
  `done` and `problem`, and all of them together at most 3 times in ten minutes and 10 times an hour; the rest is
  listed in the dashboard (and the Mac icon's menu) only. A client shows several new ones at once as one notification.
- **Notifications show on a locked screen:** name what waits, never its contents ("a mail waits for your yes", not
  its recipient or subject).
- Only what needs the person: no "model loaded", no progress.

Shown by the Mac app's menu bar icon, and on Linux by `./ai-serve notify` (`installer/notifier.py`: `notify-send`,
else D-Bus through `gdbus`; `--autostart on` starts it with the desktop session, `--once` prints what waits).

ai-serve itself adds tool calls waiting for a yes (`/v1/tools/confirmations`) and plugin setups waiting for the
owner's go. `GET /api/notices` → `{"notices": [{"id", "source", "source_name", "kind", "key", "text", "count", "since",
"notify", "allowed"}], "settings", "started"}`: a client shows a system notification for each `notify: true` whose
`id` it hasn't shown yet, and forgets what it showed when `started` changes (a restarted gateway counts from 1 again;
rules: `backend/notice_rules.py`).

## Settings (every capability, optional)

One format for every plugin, shown in its card on *Apps & Services* (owner 2026-12-11). The plugin's status names the
address: `"settings": "/plugin/settings"` (a plain path on its own port -- in the status and not the manifest, so older
gateways, which refuse unknown manifest fields, just don't show it).

- `GET` → `{"fields": [...], "note"?}`. Each field: `key` (`[a-z][a-z0-9_]{0,40}`), `type`, `label` (English), optional
  `labels` {"de": ...}, `help`, `helps`, `value`. Types: `bool`; `choice` with `options` [{`value`, `label`,
  `labels`?}]; `text` (`max_length`, `placeholder`); `number` (`min`, `max`, `integer`); `list` (of texts);
  `secret` -- its `value` is only `{"set": bool}`, never the secret.
- `PUT {"values": {key: value}}` → the fields again (200), or 400 `{"errors": {key: "why"}, "errors_i18n"?: {"de":
  {key: "warum"}}}`. Only keys the plugin
  listed arrive, with well-typed values (`backend/plugins/settings.py` checks them first); an empty secret is left out
  (= keep it). The plugin still checks every value itself.
- The dashboard reaches it through `GET/PUT /api/plugins/<id>/settings` -- the owner at home only, and changes only
  from the dashboard's own page. A plugin answers its settings address only from this machine and refuses requests
  carrying a browser `Origin` of another page.

## Downloads: `install` (every capability, optional)

What a plugin can still download for this machine -- models, engines, their environments. Owner, 2026-10-22: a
missing model should be downloadable from the Playground and the dashboard instead of leaving an empty list.

- `GET {install}` → `{"items": [{"id", "label", "description", "size_mb", "state", "done_mb", "error", "license"}]}`;
  `state` is `missing | downloading | installed | failed`; `size_mb`/`done_mb` may be null (unknown). List only what
  can run here (tts-serve leaves out engines whose `requires` this machine lacks, e.g. `cuda`, `darwin-arm64`).
- `POST {install} {"id"}` → `202` with the item; starts the work in the background, once (a second request while it
  runs changes nothing). `404` for an id it doesn't offer.
- The request carries **only the id** -- which files, from where and with which checksum is the plugin's own
  (shipped) business: sd-serve checks each file against GitHub's / Hugging Face's sha256, tts-serve and stt-serve
  run the provider's own `setup.sh`. Never take URLs, paths or arguments from the request.
- The gateway: `GET /api/plugins/installs` (every plugin's items, tagged `plugin`, `plugin_name`, `capability`;
  fields checked by `normalize_install`; plugins that couldn't be started are listed under `down` with the reason
  from their log, and `POST /api/plugins/{plugin}/start` starts one -- only plugins, never other apps), `POST /api/plugins/{plugin}/install {"id"}` (only `{"id"}`; dashboard
  access = this machine and the owner's devices). The Playground forwards the start only for its owner.
- **A dead route must not hang a download.** Python's own connect waits the whole timeout on each address, in the
  resolver's order -- with an IPv6 address nothing gets through, a download (or a model library asking Hugging Face
  on load) hung for over an hour here (2026-12-09). Every official plugin ships ai-serve's `sdk/netfix/sitecustomize.py`
  as `netfix/sitecustomize.py` and its `run.sh` exports `PYTHONPATH="$PWD/netfix${PYTHONPATH:+:$PYTHONPATH}"`, so
  every Python process it starts (workers in other environments too) tries each address for at most 10 s, lets IPv6
  and IPv4 take turns and tries a family that timed out last (shared for 10 min in `~/.cache/ai-serve/`). Do the same
  in a plugin of your own; `AI_SERVE_NETFIX=0` switches it off.

## Which plugins exist

Each in a repository of its own, installed from *Apps & Services → Plugins*, the Playground page that needs it, or
`./ai-serve plugin add <url>`: [ai-serve-tts](https://github.com/geonom/ai-serve-tts) (`tts`),
[ai-serve-piper](https://github.com/geonom/ai-serve-piper) (`tts`, CPU, MIT -- also the template for new plugins),
[ai-serve-stt](https://github.com/geonom/ai-serve-stt) (`stt`), [ai-serve-sd](https://github.com/geonom/ai-serve-sd)
(`image`), [ai-serve-image](https://github.com/geonom/ai-serve-image) (`image` with MOSS-Image, also the `video` plugin
-- LTX-2.5, Wan 2.2 -- and the `audio` plugin for sound effects and music),
[ai-serve-vision](https://github.com/geonom/ai-serve-vision) (`vision`) and
[ai-serve-strata](https://github.com/geonom/ai-serve-strata) (`llm`, `gpu: exclusive`). Document reading
(NuExtract3) still lives in the gateway; it could become a `documents` plugin. No plugin exists yet for 3D, translation, moderation,
tools or realtime -- the contracts are there so the first ones fit.


## Installable plugins

`GET /api/plugins/available` lists the plugins ai-serve can install with a click: the official ones (repositories
`github.com/geonom/ai-serve-<kind>`) and your own entries in `plugin_sources.json` (path: `PLUGIN_SOURCES_FILE`):

```json
{"plugins": [{"id": "my-plugin", "name": "My plugin", "repo": "https://example.org/me/my-plugin",
              "capabilities": ["translate"], "manifest_id": "my-plugin", "description": "...", "size_gb": 1.5,
              "license": "MIT", "platforms": ["linux", "darwin"]}]}
```

`id` is the folder it is cloned into, `manifest_id` the `id` in its `llama-serve.service.json` (how ai-serve tells it
is installed). An entry can't replace an official one. A plugin doesn't need an entry to work: one added with
`./ai-serve plugin add <git-url>` or put into a plugins folder is found by its manifest.

### Installing one

`POST /api/plugins/add` with `{"id": "<from /api/plugins/available>"}` or `{"url": "<git URL>", "name": "<folder>"}`
(only you, from this machine or your own devices -- not with the API key alone). It answers
a job: `cloning` -> `awaiting_confirmation` with a `plan` (folder, repository, what it provides, size, licence, the
exact setup command) -> `POST /api/plugins/add/{job}/confirm` runs its `setup.sh` (`setting_up`, its output in
`logs/plugin-setup-<folder>.log` and in the job's `output`) -> `done` / `failed`. `.../decline` stops before the
setup, `.../cancel` stops a running setup. **Nothing of the cloned repository runs before you confirm** -- but once
it runs, a plugin can reach everything your account can (files, tokens such as `HF_TOKEN`, the network): look at
its repository before the yes, or have an assistant such as Claude review it. The plan
is read from the list entry and the manifest. Nothing is deleted automatically: a declined, cancelled or failed
install keeps its folder (`PLUGINS_DIR`, default: the `plugins` folder of `SERVICE_ROOTS`). A repository without
`setup.sh` waits for your yes too -- its plan names the start command, which would otherwise run whenever its
abilities are needed; the yes just lets ai-serve start it. Until then the folder carries `.ai-serve-not-set-up`, and
ai-serve never starts it (not on demand, not from Apps & Services, not by autostart). Such a folder -- declined, or
waiting when the gateway restarted -- is set up later with `{"folder": "<name>"}` (or its list `{"id"}`): its plan
again and your yes, nothing is cloned; `GET /api/plugins/available` lists it with `folder` and state `not_set_up`,
also when it was added by URL (the dashboard: "Set up …"). Jobs: `GET /api/plugins/add`, `GET /api/plugins/add/{job}`.
