# Contract: coordinator ↔ node agent

The coordinator (ai-serve's gateway) and the node agent (`node_agent/llama_serve_node.py`, on another device) are
updated independently -- each device's owner decides when its agent changes. So this interface is a contract:
**any coordinator works with any released agent, and any agent with any released coordinator.**

Secured by `tests/unit/test_agent_contract.py`, which runs the current coordinator code against the real files of
every released agent (`tests/fixtures/agents/agent_<version>.py`, frozen copies -- never edited).

## Rules

1. **Only add.** A field, endpoint or optional request field may be added. Nothing that is listed here as promised
   may be removed, renamed, change its type or its meaning.
2. **Readers tolerate.** The coordinator reads only the fields promised here and treats every other field as
   optional (absent = the documented default). It ignores fields it doesn't know.
3. **Senders stay within the oldest reader.** A request field that older agents don't accept is sent only when it is
   needed (example: `mode` on `POST /v1/instances` is sent only for embedding / reranking -- chat requests stay valid
   for agent 0.1.0, whose start request refuses unknown fields).
4. **Breaking changes need a new protocol.** `GET /v1/node` may report `protocol` (integer); absent = 1. A change
   that can't follow rule 1 raises it, and the coordinator keeps speaking every protocol still in use.
5. **A release is frozen.** Each released agent version is added to `tests/fixtures/agents/` unchanged, and the
   contract tests run against it from then on.

Released agents: 0.1.0 (2026-10), 0.2.0, 0.2.1 and 0.2.2 (all 2026-12-03), 0.2.3 (2026-12-09: archive extraction checks where links really point; current).

## Transport and errors

- HTTP/1.1 + JSON on the device's overlay address; every request carries `Authorization: Bearer <node token>`.
  Unauthorized → **401** `{"error": "unauthorized"}`, no detail (the reason is logged on the device only).
- A refusal is a 4xx with `{"error": "<reason for a person>"}`; unknown path → **404** `{"error": ...}`; an unknown
  instance → **404**. The coordinator shows `error` to the owner and never parses it.

## Endpoints (protocol 1)

| Call | Body | Answer (promised fields) |
|---|---|---|
| `GET /v1/node` | | `agent_version` str, `platform` str, `machine` str, `facts` {`platform`, `machine`, `gpu_vendors` list, `cuda_driver` [major, minor] or null, `rocm` bool, `vulkan` bool}, `accelerators` [{`index` int, `kind` str (`metal` `cuda` `rocm` `vulkan` `cpu`), `name` str, `total_mb` int, `free_mb` int or null, `budget_mb` int (optional)}], `runtime` {`llama_server` str or null}, `runtime_kinds` [str], `instances` [instance]. Optional since 0.2.0: `runtime_updates` (`off` `ask` `on`); since 0.2.1: `agent_sha256` (hex of the running code). |
| `GET /v1/models` | | `models` [{`name` str (path relative to a model dir), `size_mb` int}] |
| `POST /v1/instances` | `model` str, `ctx_size` int, `gpu` int or null; optional `mode` (`chat` `embedding` `reranking`), `pooling` str | **201** instance |
| `GET /v1/instances/{id}` | | instance |
| `DELETE /v1/instances/{id}` | | 200 |
| `* /v1/instances/{id}/proxy/<path>` | the llama-server request | the llama-server answer, streamed; only `v1/…`, `health`, `props`, `tokenize`, `detokenize`, `completion`, `embedding`, `rerank` (anything else, e.g. `slots`: 403); 503 while the instance isn't ready |
| `GET /v1/runtimes` | | `active` str or null, `install` {`state` str, …} |
| `POST /v1/runtimes` | `tag` (`b<digits>`), `variant` str, `files` [{`name`, `url` (llama.cpp's GitHub release download), `sha256`, `size`}] | **202** {`state`, …}; since 0.2.0 the device may refuse (4xx, `error`) or answer `state: awaiting_confirmation` |
| `GET /v1/downloads` | | `downloads` {name: {`state` (`downloading` `done` `failed`), …}}, `files` [{`name`, `size_bytes`, …}] |
| `POST /v1/models/download` | `name`, `sha256`, `size`, `sources` [url] | **202** |
| `DELETE /v1/downloads/{name}` | | 200; 409 while in use |
| `PUT /v1/budgets` | {"<accelerator index>": MB} | `budget_mb` |

**instance** = {`id` str, `model` str, `state` (`loading` `ready` `failed` `exited`; more may come -- anything but `ready` = not usable), `ctx_size` int, `gpu` int or
null; optional `mode` (absent = `chat`), `pooling`}.

`install.state` values: `idle`, `installing`, `installed`, `failed`; since 0.2.0 also `awaiting_confirmation`,
`declined`. A coordinator shows unknown states as they are.

## The other direction (agent → coordinator)

The agent calls the coordinator only to enroll (`POST /api/cluster/enroll` with a one-time code) and to download a
model it was told to fetch (`GET /api/cluster/models/{name}`, checked against the sha256 it was given). Same rules.
