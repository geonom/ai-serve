# Contract: gateway ↔ plugins

Plugins are apps in their own repositories (tts-serve, stt-serve, image-serve, sd-serve, vision-serve, the Piper
plugin, ...) that declare what they provide in `llama-serve.service.json` (`provides`, spec: `docs/plugins.md`) and
answer the gateway at those paths. Gateway and plugins are updated independently, so this interface is a contract:
**a new gateway keeps understanding every released plugin, and a plugin keeps answering in the promised form.**

## What protects it

| Test | Holds |
|---|---|
| `tests/unit/test_plugin_contracts.py` | the rules themselves (`backend/plugins/contracts.py`): every field of a plugin's answer is checked, unknown fields dropped, a broken entry is an error for that entry only, paths only on the plugin itself |
| `tests/unit/test_plugin_answers_contract.py` | the **real answers** of the plugins, frozen in `tests/fixtures/plugins/<plugin>/<date>/<capability>.<endpoint>.json` (catalog, status, install): today's rules read every one of them completely -- no catalog entry dropped, no field like `tasks` / `languages` / `aspect_ratios` lost, no install item lost, status read as it was |
| same file | the **real manifests**, frozen in `tests/fixtures/manifests/<app>.<date>.json`: still valid, every declared endpoint at its path, the GPU mode as declared |
| each plugin's `tests/test_ai_serve_contract.py` | the other direction: the plugin's **current** catalog, status and install answers, read with the gateway's own rules (`contracts.py` from an ai-serve checkout -- the plugin's CI checks one out, `AI_SERVE_CORE`) -- complete, no entry dropped. In ai-serve-tts, -stt, -image, -sd, -vision and -piper |

## Rules

1. **Only add** -- on both sides. The gateway may learn new capabilities, endpoints and catalog fields; it never
   stops accepting a manifest field, an endpoint name, a capability or an answer field that a released plugin uses.
   A plugin may add fields; it never removes or renames a field the gateway reads.
2. **The gateway tolerates.** Unknown fields in an answer are dropped, not refused; one broken catalog entry costs
   only that entry; an unknown job status or install state is shown as it is.
3. **A plugin stays within the oldest gateway it supports.** New manifest fields are refused by older gateways
   ("unknown field") and drop the plugin there -- so a plugin uses a new manifest field only together with a note of
   the gateway version that knows it (`docs/plugins.md`), and keeps working without it where it can.
4. **Breaking changes get a new name.** A different answer shape is a new endpoint name (or capability), never a
   changed meaning of an existing one.
5. **Released answers are frozen.** After a plugin release (or when its answers change), record them again:
   `PYTHONPATH=. venv/bin/python scripts/record_plugin_answers.py` -- it writes a new `<date>` folder and keeps the
   old ones, so every version stays covered. The recorder removes local-only models, LoRA names and this machine's
   paths (the fixtures are public); the access capability (shares, people) is never recorded.

## The promised forms (summary -- details per capability in `docs/plugins.md`)

- **catalog**: an object with the capability's list (`data`, or `engines` for tts/stt, `tools` for tools) of entries
  with at least `id` (`[a-z0-9][a-z0-9._-]{0,63}`), plus per capability `tasks`, `languages`, `aspect_ratios`,
  `resolutions`, `steps`, ...; `license`, `commercial_use`.
- **status**: `busy` bool, `ready` bool, `facts` [{`label`, `value`}], `workers` [{`id`, `label`, `pid`, `busy`,
  `loaded`, `gpu`, `last_used`}]; optional `loading` {`what`, `done_mb`, `total_mb`, `since_s`, `message`} while a
  model downloads or loads (added 2026-12-08). The status keeps answering during a load -- a plugin loads in the
  background, so the gateway can tell "busy loading" from "not running" and show the progress.
- **install**: `items` [{`id`, `state` (`missing` `downloading` `installed` `failed`), ...}]; `POST {"id"}` starts one.
  Optional per item (added 2026-12-08): `tasks` [words like `image`, `edit`, `video`, `music`, `sfx`, `cutout`,
  `upscale`] -- what it is for; `suggested` bool -- the plugin recommends it on this machine; `fits` bool -- it fits
  this machine's memory; `why` -- a short reason. Pages preselect by them; nothing is downloaded unasked.
- **jobs**: `POST` -> 202 `{id}`; `GET {id}` -> `status` (`queued` `running` `done` `failed` `cancelled`),
  `progress`, `message`, `error`, `result.files` [{`name`, `url`}] under the plugin's own paths; `POST {id}/cancel`.
- **release** (`gpu: shared`): frees idle GPU memory, 409 while busy.
- **tools** (`tools/list`): `name`, `description`, `inputSchema`, `risk`; optional `confirm: "always"` (2026-12-10),
  `personal` bool + `reads` text (2026-12-11: reads the owner's own data; not offered through MCP unless allowed).
- **settings** (added 2026-12-11, optional): the status names `settings` (a path); `GET` there → `fields`
  [{`key`, `type` (`bool` `choice` `text` `number` `list` `secret`), `label`, `value`, ...}], `PUT {"values"}` → the
  fields again or 400 `{"errors"}`. A secret's value is only `{"set": bool}`. Details: `docs/plugins.md`, Settings.

## Not yet covered

- Plugins that weren't running when the answers were recorded (model-bench's `advice`), Strata's `llm` catalog (an OpenAI `/v1/models`).
