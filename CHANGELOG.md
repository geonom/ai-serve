# Changelog

What changed between releases. What has actually been run on which machine is in
[docs/status.md](docs/status.md); this list does not repeat it.

## v0.4.1.1 (2026-12-13)

### Fixed

- **The setup page could leave its address behind:** stopped right after it had written its address file (a Mac
  app's icon reads it to say "being set up"), the page ended without removing it. A test on GitHub's macOS runner
  caught it now and then.

## v0.4.1 (2026-12-13)

### Added

- **The code sandbox on a Mac:** [ai-serve-code](https://github.com/geonom/ai-serve-code) runs Python in macOS's own
  sandbox (`sandbox-exec`) there -- no network, no reading of your files, writing only its work folder, time, process
  and memory limits; installable under *Apps & Services -> Plugins* on a Mac too. Its escape tests pass on GitHub's
  macOS runner; not yet tried on another Mac.

### Changed

- **"No room" from a model server is not retried at once:** a chat whose model server answers 507 (no memory or GPU
  room -- ai-serve-splash says so when the Mac is short of memory) returns that answer instead of trying again three
  times. Each try repeated a long start that failed the same way (test Mac: 35-50 s each).

## v0.4.0 (2026-12-13)

### Added

- **Notices:** `GET /api/notices` lists what waits for the person -- a tool call waiting for a yes, a plugin setup
  waiting for the owner's go, and what plugins say at their new optional `notices` endpoint (`needs_you`, `done`,
  `problem`) -- and which of them may pop up as a system notification (at most one per plugin and minute or ten
  minutes, problems only once they happened again, texts without contents). *Access & API -> Notices* sets whether
  notices show at all, which kinds and from which plugins. The Mac menu bar icon counts and lists them and shows
  the ones marked `notify` as system notifications; on Linux `./ai-serve notify` does it (`--autostart on` with the
  desktop session). Never more than 3 pop-ups in ten minutes and 10 an hour for all plugins together; several new
  ones at once come as one notification.
- **Language models on a Mac through Splash:** the plugin [ai-serve-splash](https://github.com/geonom/ai-serve-splash)
  serves the models [Splash](https://github.com/incoai/splash) suggests for the Mac's memory (Qwen4-35B-A3B and
  others; M3 or newer, macOS 26.4 or later), one at a time, started when asked for; installable in *Apps & Services ->
  Plugins*.
- **Tools for agents (tool hub):** `GET /v1/tools`, `POST /v1/tools/call` and an MCP endpoint `/v1/tools/mcp` gather
  the tools of `tools` plugins. Every tool is off until you switch it on (*Access & API → Tools for agents*); tools
  that reach the internet or run code ask you first (`202` + a confirmation you answer in the dashboard), and one
  marked `"confirm": "always"` (sending mail) asks every time. A file a tool fetched (a picture or PDF) comes
  through `GET /v1/tools/files/<plugin>/<id>`, never inside a result. New plugins: [ai-serve-web](https://github.com/geonom/ai-serve-web)
  (search, read pages, download pictures and PDFs; Wikipedia without setup, the whole web through
  [ai-serve-searxng](https://github.com/geonom/ai-serve-searxng)),
  [ai-serve-code](https://github.com/geonom/ai-serve-code) (Python in a sandbox, Linux) and
  [ai-serve-mail](https://github.com/geonom/ai-serve-mail).
- **Plugin settings:** one format for every plugin, shown in its card on *Apps & Services* (*Settings*): switches,
  choices, texts, numbers, lists and secrets (a secret is never shown again). The plugin names the address in its
  status; the gateway checks its answer and your changes before they reach it (`GET/PUT /api/plugins/<id>/settings`,
  owner at home, from the dashboard only). Contract: [docs/plugins.md](docs/plugins.md), Settings. New plugin
  [ai-serve-folders](https://github.com/geonom/ai-serve-folders): folders you open, as read-only tools for agents.
- **Your data apart from abilities:** a tool can say it reads your own data (`"personal": true`, and what). *Tools
  for agents* shows such tools under *Your data*; agents through MCP (Claude Code and the like, usually with an
  outside model) don't get them unless you switch that on.
- **Office documents from tools:** besides pictures and PDFs, a tool can hand on Word, Excel and PowerPoint files and
  their OpenDocument kin (`GET /v1/tools/files/...`); every file's first bytes must match its type. New plugins:
  [ai-serve-libreoffice](https://github.com/geonom/ai-serve-libreoffice) (documents, spreadsheets, slides with
  LibreOffice, in a working folder you choose) and [ai-serve-nextcloud](https://github.com/geonom/ai-serve-nextcloud)
  (your Nextcloud's calendar and notes).
- **Maps:** new plugin [ai-serve-maps](https://github.com/geonom/ai-serve-maps) -- places, distances, routes and map
  pictures from OpenStreetMap as agent tools, by OpenStreetMap's usage policies.
- **Assistant:** capability `assistant` and `POST /v1/assistant/jobs` (a goal and files in, a job with `result.text`,
  `files`, `data` out), first plugin [ai-serve-assistant](https://github.com/geonom/ai-serve-assistant).
- **LoRAs through `/v1/images`:** `GET /v1/images/loras[?model=]` lists the image plugins' LoRAs with the models each
  was made for; `/v1/images/generations` takes `loras: [{name, strength}]`, `/v1/images/edits` the same list as JSON
  in a `loras` field, for models whose `/v1/images/models` row says `loras: true`. Before, LoRAs were only reachable
  through ComfyUI's own job API (`/api/comfyui/*`). Needs the current ai-serve-image (2026-12-13).
- **Qwen4-35B-A3B on a Mac through mote:** a new plugin, ai-serve-mote, runs
  [mote](https://github.com/ddalcu/mote) (an engine in Zig and Metal for this one model) on Apple Silicon with macOS 26
  or later. Offered in the setup (not ticked) and listed under Plugins. Not yet tried on a Mac.
- **Second brain:** a new plugin, ai-serve-brain, keeps notes for the assistant and other agents in a folder of
  your Nextcloud (or a folder here): what is true now, a log per day, a page per person and project. Agents change
  a page only by replacing a current fact (the old one moves to the page's log) or adding to a log. A new brain
  starts with a short setup dialog; what goes into your own pages waits for your click. Installable under Plugins.
- **Text recognition on the CPU:** a new plugin, ai-serve-ocr (RapidOCR), reads scans and photos of pages without a
  graphics card, about half a second per page here. `/api/ocr` uses it for plain text with `"engine": "text"`, and
  by itself on a machine without a graphics card; structured extraction stays with the document model.
- **Plugin installs on a shaky connection:** `git clone` tries again after a network error, setup downloads wait
  longer, a lost connection is waited for and the step goes on by itself, and every failed install has *Try again*.

### Fixed

- **A chat retried after an upstream failure changed the prompt:** when a model server failed (a crash while
  starting, a 503, a lost connection), the next try added "Your previous response failed validation: <the error>.
  Please output valid JSON." to the conversation -- a model then got a plugin's start log as its own mistake and
  answered in JSON. Such a retry now goes out unchanged; only llama.cpp's rejection of the model's tool-call output
  keeps its note.

## v0.3.2-beta (2026-12-10)

### Fixed

- **LoRA adapters with llama.cpp b13004 and newer:** several adapters were passed as repeated `--lora` flags, of which
  newer llama.cpp keeps only the last -- a request for one adapter could get another. They go as one comma list now.

### Changed

- **A request without `keep_alive` no longer shortens it:** a longer time set by an earlier request stays (5 minutes
  remain the floor). And a model reloaded without `ctx_size` gets the context it last ran with, not the default
  32000. Together they kept an agent's model from being unloaded in a pause and coming back too small for its history.
- **A model loads with the adapter the request names only** (none for a plain request). Loading every fitting adapter
  at once ran the card out of memory; switching to another adapter now reloads the model.

## v0.3.1-beta (2026-12-10)

### Changed

- **`/v1/chat/completions` without `max_tokens` or `temperature`** passes none on: the model writes until its context
  ends and samples with its own defaults, as OpenAI and llama-server read it. Before, the gateway filled in 2048 tokens
  and 0.7, which cut off coding agents that write a whole file in one reply. A caller that names a limit keeps it.

### Fixed

- **OpenAI's JSON mode** (`response_format: {"type": "json_object"}`) works: the model answers in JSON mode and the
  answer has to parse as JSON. It used to be taken for a JSON schema, and every answer ended in 422 after four tries.
  `{"type": "text"}` is a plain chat (and may stream).

## v0.3.0-beta (2026-12-10)

### Added

- **A disk image for Macs with Apple Silicon** (`ai-serve-arm64.dmg`; none for Intel): the app ai-serve opens the setup page
  in the browser, later the dashboard, and puts a small status icon in the menu bar. Unsigned; built for every tag
  and attached to its release.
- **The benchmark as a plugin** ([ai-serve-benchmark](https://github.com/geonom/ai-serve-benchmark), early alpha):
  installable by a click under Apps & Services → Plugins.
- **Versions in the dashboard:** ai-serve's release in the side bar, each installed plugin's version in the
  plugin card.
- **Choosing models after installing a plugin:** the Playground (and the plugin's download list) shows the models
  for a page's purpose, the ones suggested for this machine ticked; nothing is downloaded unasked. Wan 2.2 (picture
  → video) can be downloaded with ai-serve-image.
- **Progress everywhere a step takes long:** the setup page shows the whole plan, a bar and the time left; plugin
  setups and model loads report how far they got; the Playground says "getting ready" instead of an error.
- **Updating the Mac app** over a running version, and the app says when it was updated.
- **Several llama.cpp versions side by side** (*Compute & models → More → llama.cpp versions*): install a release by a click
  or add a folder of your own; a table shows which model loaded with which version, how fast, and a short probe on
  request. A load that a version can't run (an unknown architecture, for example) tries the next version known to
  work, by itself. How-to: [docs/UPDATE_LLAMA_CPP.md](docs/UPDATE_LLAMA_CPP.md).
- **Setting up a plugin later:** a plugin that waits for your yes (declined before, or added by URL) shows
  *Set up …* in the Plugins card; its plan comes again, nothing is downloaded again.

### Changed

- **One ai-serve per user on a machine.** A second installation doesn't start while another runs; it names the
  running one and offers to stop it. `AI_SERVE_MULTI=1` lets both run (development).
- **Installing ai-serve-image by a click sets up ComfyUI only**; its models are chosen afterwards.
- **A plugin's port held by another program is never used**; a 503 says why (`X-AI-Serve-Plugin-State`).
- On a Mac, transcription uses mlx-whisper (ai-serve-stt; not yet tried on a Mac).
- **Downloads don't hang on a dead network route.** With an IPv6 address that gets nothing through, a download or a
  model load asking Hugging Face could wait for an hour; the gateway and every plugin now try each address for at
  most 10 s and let IPv6 and IPv4 take turns.
- **Calmer dashboard and Playground:** rarely used settings are folded away, cards without anything to show stay
  hidden, and the Playground's pages sit in four areas (Text, Images, Video, Speech). The Playground asks the gateway
  again when the page is reloaded (the "Ask again" button is gone).
- **The Playground's *Compare texts*** starts with examples from real use: messages that mean the same in other
  words or another language, and the passage of a business's terms that answers a question.
- **Documentation:** the READMEs describe and show what each part does; installing, security and what has been
  tried where are pages of their own ([docs/install.md](docs/install.md), [docs/security.md](docs/security.md),
  [docs/status.md](docs/status.md)); the Playground has a README.
- For development: `AI_SERVE_NO_ADOPT=1` (with `AI_SERVE_MULTI=1`) keeps a second gateway from taking over the first
  one's running models.

### Security

- **Another user account on the same computer needs the API key** (Linux and macOS); before, everything reaching
  127.0.0.1 counted as you.
- **Web pages can't act as you:** a request a foreign site starts is refused, and installing, starting or exposing
  things is taken only from the dashboard itself (not from another local page). `/terminate` is POST only.
- **Nothing of a plugin runs before your yes**, also without a setup script; a plugin not set up is never started.
  Before the yes, ai-serve recommends looking at it or having an assistant such as Claude review it.
- Archive extraction (llama.cpp downloads, device agent 0.2.3) follows no chain of links out of its folder; the
  Hugging Face token goes only to https://huggingface.co; GitHub tokens aren't handed to plugins; the dashboard
  escapes names it shows.

## v0.2.0-alpha (2026-12-06)

### Upgrading from v0.1.0-alpha

- **Plugins are no longer bundled.** Each one has its own repository (`github.com/geonom/ai-serve-<kind>`), and the
  installer clones what you choose. After `git pull` the code of a plugin installed with v0.1.0 is gone from
  `plugins/`, but its environment and models are still there: `./ai-serve plugin adopt --all` turns each folder into
  a clone of its repository and keeps the rest (`./ai-serve start` reminds you).
- **Thinking is off unless asked.** llama.cpp models get `enable_thinking: false` unless the request sets
  `thinking: true` or its own `enable_thinking`. Apps that relied on a template's default must ask for it.
- **Spielwiese is now the Playground** (`apps/playground`).

### Removed

- Parts that were made for the developer's own setup and never worked without pieces that weren't published: an
  external API for clients on the internet with its tunnel scripts, sharing apps with other people (with its sign-in
  building blocks and per-person limits in the Playground), and the forwarding to a separate fine-tuning app. They
  are no longer part of the release.
- Requests that a tunnel marks as coming from the internet (Tailscale Funnel, Cloudflare Tunnel) are refused on
  every path.

### Installing

- A setup page in the browser (`python installer/wizard.py`) with the same steps as `./ai-serve setup`.

  ![The setup page: this computer, and the suggested offers ticked](docs/images/changelog/setup-page.webp)
- The setup suggests what fits the machine -- GPU memory (on a Mac the part of the RAM the GPU may use), RAM and
  free disk; `./ai-serve offers` shows the reasons, `--recommended` takes them.
- `--skip-llamacpp` says which llama-server will be used and warns when it is far behind the newest release.
- `--offers ""` sets up nothing but ai-serve itself; without a terminal to ask in, the setup stops instead of
  taking the suggestions.

### Plugins

- Install a plugin by a click: a *Plugins* card on Compute & models shows what its setup will do before it runs.
  `./ai-serve plugin add <git-url>` for any other.

  ![The Plugins card on Compute & models](docs/images/changelog/plugins.webp)
- Plugin answers and manifests are frozen as contracts, so a plugin release that would break ai-serve fails its tests.
- New in the plugins (details in their own changes):
  [ai-serve-image](https://github.com/geonom/ai-serve-image) -- video (LTX-2.5, Wan 2.2), sound effects and music,
  FLUX.2 [klein], MOSS-Image also without NVIDIA, cutting out with BiRefNet, Mac fixes;
  [ai-serve-tts](https://github.com/geonom/ai-serve-tts) -- Chatterbox through MLX on a Mac;
  [ai-serve-stt](https://github.com/geonom/ai-serve-stt) -- Whisper large-v3-turbo with an NVIDIA GPU, medium
  without; [ai-serve-vision](https://github.com/geonom/ai-serve-vision) -- faces in photos;
  [ai-serve-sd](https://github.com/geonom/ai-serve-sd) -- Iris; [ai-serve-piper](https://github.com/geonom/ai-serve-piper).

### API

- Anthropic's `/v1/messages` and OpenAI's `/v1/responses` on the gateway, through llama-server's own converters.
- Video jobs (`/v1/video/jobs`) with a prompt writer (`/v1/video/prompt`); music and sound jobs (`/v1/audio/jobs`).
- Faces in photos: `/v1/vision/analyze` (objects: the API has the switch, no model yet).
- Decision models: `/v1/systemone`.
- Voices: synthetic voices (`voice: synthetic:<id>`, designed, never recorded) and your own voices
  (`/v1/audio/voices`, `voice: my:<id>`).
- Long non-streamed chats can be cancelled (`/v1/chat/cancel`); chat answers carry llama.cpp's own timings.
- A model on no machine is a 400, and refusals carry OpenAI's error object.
- `/v1` is frozen as a contract: additions only, a breaking change gets a new path.

### Language models

- LoRA adapters per request (`<model>+<adapter>`).
- One model over several GPUs of the same machine, only when asked (`gpu_id: "all"`).
- MoE layers on the CPU (`n_cpu_moe`), DFlash drafters, GPUs named by UUID.
- *Auto* no longer queues behind a busy model.
- The VRAM a load needs is estimated closer to what it takes: models split into several files with all their parts,
  tables llama.cpp keeps in RAM left out, the context's KV cache from the model's header.

### More machines

Other computers of yours -- a MacBook, a second PC -- can run models too: a request for a model this machine can't
serve goes to a computer that has it and room for it, and that computer computes the answer (models are not split
across computers). They don't need a full ai-serve:
they run a small agent (one Python file). Put both machines in the same private network (Tailscale is the one
tested), set `NETWORK_PROVIDER=tailscale` in `ai-serve.local.env`, and *Compute & models → Add a machine* gives a
one-time command for the new computer. Step by step: [docs/devices.md](docs/devices.md).

- Run a model on a chosen device (`<model>@<device>`); a model the device doesn't have is copied there first.
- What is out of date -- this machine's llama-servers, each device's agent and llama.cpp -- at a glance on
  Compute & models (`GET /api/versions`).
- The coordinator and the device agent keep a tested contract; an older agent keeps working.

### Security

- Host and Origin checks against DNS rebinding and cross-site requests.
- README: where models come from -- reported harmful models on Hugging Face and what helps.

### Playground

- Pictures made here are at hand on every picture field: “Choose from My images” for edit, style, video start
  picture, enlarge and cut out, and buttons on each finished picture to use it there.

  ![A finished picture with the buttons to use it next](docs/images/changelog/use-this-picture.webp)
  ![Choose from My images, here for cutting out](docs/images/changelog/choose-from-my-images.webp)

## v0.1.0-alpha (2026-10-22)

First public release.
