# Playground: settings and how it works

Back to the [README](../README.md).

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `PLAYGROUND_PORT` | `8037` | port (ai-serve sets it when it starts the app) |
| `AI_SERVE_URL` | `http://127.0.0.1:8030` | the gateway it talks to (`LLAMA_SERVE_URL` is read first, if set) |
| `PLAYGROUND_UPSTREAM_KEY` | unset | a Bearer key, for a server that wants one |
| `PLAYGROUND_DATA` | `data/` here | where *My images* and the comparisons are kept, per person |
| `PLAYGROUND_PYTHON` | ai-serve's environment when the Playground lives in `ai-serve/apps/`, else `./.venv`, else `python3` | the Python `run.sh` uses (3.9+, standard library only) |

The old `SPIELWIESE_*` names still work.

## How it works

- `playground/server.py` serves `static/` and passes `/api/*` and `/v1/*` calls on to the gateway, streaming
  answers through (the chat streams).
- **Only the calls its pages need are passed on** (`playground/policy.py`, threat model in its docstring, tests
  `tests/test_policy.py`): the gateway trusts calls from this machine, so the Playground must not become a way into
  its management. Chat, catalogs, pictures, speech, documents, video and the downloads of missing models are passed
  on; starting and stopping, services, devices and settings never. Installing a plugin a page needs is passed on
  only for the owner on this machine or their own devices, and only for the plugins the pages offer
  (`tests/test_plugin_install_policy.py`). The real client goes along as `X-Forwarded-For`, so the gateway's own
  access rules still decide.
- **With another server than ai-serve** (`playground/backends.py`, tests `tests/test_backends.py`,
  `tests/test_standard_server.py`): the model list is built from `/v1/models` (the kind guessed from the name), the
  picture and speech catalogs answer "unavailable" with a reason, and the chat has no "Auto". Tried with a plain
  llama-server standing in for LM Studio: overview, model list, chat in the browser.
- **Per person:** *My images* and the comparisons are kept under `PLAYGROUND_DATA`, by the person the request comes
  from; on this machine that is the owner.
- **Languages:** English is the source; `static/i18n.js` (a copy of ai-serve's) and `static/i18n.de.js` give the
  German.
- **Help:** every page has a help dialog (`static/help.js`) with a screenshot from `static/help/`, taken by
  `scripts/help_screenshots.py` (headless Chromium via Playwright against a running Playground).

## Tests

```bash
python3 -m unittest discover -s tests -t .       # the server and its rules
node --test tests/*.test.mjs                       # the page logic
```
