# ai-serve-sd

An image plugin for [ai-serve](https://github.com/geonom/ai-serve): pictures from descriptions with
**Iris-3B Turbo** (Apache-2.0, pixel-space, 4 steps, no CFG) through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server`. Small and quick to set up;
English lettering in images comes out clean, German does not.

## Install

In ai-serve: Compute & models → **Plugins** → *Images (Iris)* → Install, or

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-sd
cd plugins/ai-serve-sd && ./setup.sh --models
```

`./setup.sh` makes the plugin's Python environment and downloads the prebuilt stable-diffusion.cpp for this machine
(macOS arm64: Metal; Linux x86_64: Vulkan when available, else CPU), every file checked against its sha256;
`--models` also fetches Iris and its text encoder from Hugging Face.

## What it offers

The `image` capability (`llama-serve.service.json`): a catalog (`iris-turbo`, aliases `iris`, `iris-3b-turbo`) and
OpenAI-style `/v1/images/generations` with `aspect_ratio` and `seed`. ai-serve starts it on demand and asks its GPU
manager before loading; `sd-server` is stopped again after five idle minutes.

## Tests

`./setup.sh && .venv/bin/python -m pytest -q` -- no GPU or model needed.

Licence: AGPL-3.0 (this plugin); Iris-3B Turbo: Apache-2.0; stable-diffusion.cpp: MIT.
