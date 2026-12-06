# ai-serve

[![tests](https://github.com/geonom/ai-serve/actions/workflows/tests.yml/badge.svg)](https://github.com/geonom/ai-serve/actions/workflows/tests.yml)

A gateway for local AI on your own machine: language models (llama.cpp), text-to-speech, speech-to-text, image
generation, video (text or picture → video), sound effects and document reading – behind **one** OpenAI-compatible
API (`/v1/...`) plus a dashboard. Installed models are loaded when a request needs them (the plugin serving them is
started too) and unloaded after a while unused or when the memory is needed for something else. Apps such as the
Playground are started by you, or with ai-serve (Autostart).

> **Alpha.** Developed and tested on Linux with NVIDIA GPUs; first runs on one Apple Silicon Mac. AMD, Vulkan-only and
> CPU-only machines are meant to work (the installer picks the matching llama.cpp build) but haven't been tried.
> Windows will come later. What exactly has been tried: [Status](#status).

> **A vibe coding project.** ai-serve was built largely through AI-assisted ("vibe") coding, for my own machines first.
> It has a sizeable test suite and the security-relevant parts were written test-first, but it has not been audited.
> **It comes without any warranty or responsibility for functionality or security** – use it at your own risk
> (see sections 15 and 16 of the [license](LICENSE)).

## Install

Requirements: `git` and [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/geonom/ai-serve.git && cd ai-serve
./install.sh
```

The installer fetches the right llama.cpp build for this machine and offers a basic set of services – all optional.
It looks at the GPU memory (on a Mac: the part of the RAM the GPU may use), the RAM and the free disk space and
suggests what fits; the suggestions are the defaults when it asks. `./ai-serve offers` shows them with the reasons,
`./install.sh --recommended --yes` takes them without asking.
Every plugin offer is cloned from its own repository (`github.com/geonom/ai-serve-<kind>`). llama.cpp, Gemma, Iris,
the ComfyUI models and the vision models are pinned and checked by sha256; Chatterbox and Whisper are fetched by
their own libraries from Hugging Face (current version, not pinned). Sizes are estimates:

| Offer | What | Approx. size |
|---|---|---|
| Gemma 4 12B, E4B or E2B (quantization-aware 4-bit) | Language model that also understands images (12B from ~12 GB on the GPU, on a Mac from 24 GB RAM) | 6.9 / 5.2 / 3.6 GB |
| Chatterbox Multilingual | Text-to-speech with voice cloning (through MLX on a Mac) | 3–7 GB |
| Piper ([ai-serve-piper](https://github.com/geonom/ai-serve-piper)) | Fast text-to-speech on the CPU, fixed voices (German, English; more in *Downloads*) – suggested instead of Chatterbox without a GPU and on Macs with 16 GB | 0.3 GB |
| Whisper (WhisperX small) | Speech-to-text; telling speakers apart with pyannote needs a free Hugging Face token (below) | 2–8 GB |
| Iris-3B Turbo | Images from text descriptions (stable-diffusion.cpp) | 5.5 GB |
| ComfyUI ([ai-serve-image](https://github.com/geonom/ai-serve-image)) | Editing images by instruction, style transfer (Qwen-Image-Edit 2511), FLUX.2 [klein] 4B, Z-Image Turbo; MOSS-Image (text in images, placing things in boxes) as a later download (without NVIDIA, e.g. on a Mac, as a GGUF). With 8–12 GB on the GPU and on a Mac only Z-Image + klein (Qwen-Image-Edit's fp8 text encoder doesn't run on Metal) | ~35 GB (8–12 GB GPU, Mac: ~18.5 GB) |
| Faces and objects in photos ([ai-serve-vision](https://github.com/geonom/ai-serve-vision)) | YuNet + AuraFace, `/v1/vision/analyze` -- offered, not suggested | 0.5 GB |

Telling speakers apart: with Whisper it uses pyannote's model, which is gated on Hugging Face – you need an account there, and then accept its terms on
<https://huggingface.co/pyannote/speaker-diarization-community-1> and put `HF_TOKEN=<your token>` into
`ai-serve.local.env`; recognising the same speaker across recordings uses it too. On an NVIDIA GPU, MOSS-Transcribe
(`engine: "moss"`) and Nemotron diarization – both downloadable from *Downloads* – need no token. Transcription itself
works without having an account and without having to accept its terms.

Then: `./ai-serve start` → <http://localhost:8030> (another port: `AI_SERVE_PORT=8031 ./ai-serve start`;
in the background: `./ai-serve start -d`; also `./ai-serve stop`, `restart`, `status`). The
**Playground** (under *Apps & Services*) lets you try everything the gateway offers. The dashboard and the
Playground are in English, with a switch to German at the top right.

## Extend

**More models** – a GGUF language model from Hugging Face: *Compute & models → Language model from Hugging Face*, or
`./ai-serve model add https://huggingface.co/<owner>/<repo>-GGUF` (whose files to trust: [Where models come
from](#where-models-come-from)). Language models, embeddings, voices, Whisper sizes, TTS engines, image models: what it takes for
each kind, in [docs/models.md](docs/models.md).


Everything except llama.cpp is a **plugin**: a separate program with a small manifest (`llama-serve.service.json`)
that ai-serve starts when it's needed. Each one has a repository of its own:

| Plugin | What it does |
|---|---|
| [ai-serve-tts](https://github.com/geonom/ai-serve-tts) | Speech output with voice cloning (CosyVoice 3, Chatterbox, OmniVoice, Qwen3-TTS, VoxCPM2) |
| [ai-serve-piper](https://github.com/geonom/ai-serve-piper) | Fast speech output on the CPU (Piper) -- also a template for your own plugin, MIT |
| [ai-serve-stt](https://github.com/geonom/ai-serve-stt) | Transcription (WhisperX with speakers, Nemotron, MOSS-Transcribe) |
| [ai-serve-image](https://github.com/geonom/ai-serve-image) | Images, video and music through ComfyUI |
| [ai-serve-sd](https://github.com/geonom/ai-serve-sd) | Images with Iris (stable-diffusion.cpp), small and quick |
| [ai-serve-vision](https://github.com/geonom/ai-serve-vision) | Faces and objects in photos (`/v1/vision/analyze`) |
| [ai-serve-strata](https://github.com/geonom/ai-serve-strata) | A large language model across all GPUs |

Install one from the dashboard (*Compute & models → Plugins*: you see what its setup will do before it runs), from
the Playground page that needs it, or at the terminal -- any other plugin too, by its git URL:

```bash
./ai-serve plugin add https://github.com/<someone>/<plugin>
./ai-serve plugin list
```

A plugin is someone else's code: its manifest is checked, and its `setup.sh` runs only after you confirm. Models a
plugin offers but that aren't installed yet can be downloaded from the Playground or the dashboard (*Compute & models
→ Downloads*). Installed before 2026-12-03, when the plugins still came
bundled under `plugins/`? After `git pull` their code is gone but their environments and models are still there --
`./ai-serve plugin adopt --all` turns each of those folders into a clone of its repository and keeps everything else
(`./ai-serve start` reminds you).

Existing OpenAI-compatible model servers such as **Ollama** or **LM Studio** can be added in the dashboard
(*Compute & models → More model servers*), on custom ports too. The other way round, the Playground can talk to such a
server directly. Both were tried with a plain llama-server standing in – not yet with Ollama or LM Studio themselves. Writing a plugin: [docs/plugins.md](docs/plugins.md),
[docs/service-manifest.md](docs/service-manifest.md). API: [docs/API.md](docs/API.md).

**Strata** (a 125B mixture-of-experts model for PCs with a dedicated graphics card and lots of RAM) can be added as
a language model with the plugin [ai-serve-strata](https://github.com/geonom/ai-serve-strata): [docs/strata.md](docs/strata.md).

## More machines

Other machines of yours – a MacBook, a second PC, a Raspberry Pi – can lend their GPU or memory. They need a private
network between them: [Tailscale](https://tailscale.com) is what has been tested (a free personal account is enough),
WireGuard, Headscale, NetBird, ZeroTier or Nebula are meant to work too but haven't been tried. With Tailscale:
install it on both machines with the same account, set `NETWORK_PROVIDER=tailscale` in `ai-serve.local.env`, then
*Compute & models → Add a machine* gives a one-time command for the new device. Step by step, and the other networks:
[docs/devices.md](docs/devices.md). Tried with a Linux PC and a MacBook; Raspberry Pi and Android not yet.

## Security

By default only this machine can use the dashboard and the API. Other devices on your local network need a key
(`LLAMA_SERVE_API_KEY`, at least 32 characters, in `ai-serve.local.env`); a private overlay network (Tailscale,
WireGuard …) can be configured. Nothing is exposed to the internet unless you set that up explicitly. ai-serve starts
and stops programs on your machine – only add plugins and apps you trust.

### Where models come from

Anyone can upload a model to Hugging Face, and harmful ones have been found there:

- **Model files that run code when loaded.** PyTorch's `.bin` / `.pt` / `.pkl` files are Python pickles and can carry
  code. JFrog found about 100 such models with code that opened a way into the loading machine
  ([JFrog, 2024](https://jfrog.com/blog/data-scientists-targeted-by-malicious-hugging-face-ml-models-with-silent-backdoor/));
  ReversingLabs found two that Hugging Face's own scan did not flag
  ([ReversingLabs, 2025](https://www.reversinglabs.com/blog/rl-identifies-malware-ml-model-hosted-on-hugging-face)),
  and JFrog later found ways around that scanner
  ([JFrog, 2025](https://jfrog.com/blog/unveiling-3-zero-day-vulnerabilities-in-picklescan/)).
- **GGUF files** (what llama.cpp loads) hold data, not code. But llama.cpp's reader for them had memory bugs that a
  crafted file could use ([Databricks, 2024](https://www.databricks.com/blog/ggml-gguf-file-format-vulnerabilities),
  [CVE-2025-53630](https://nvd.nist.gov/vuln/detail/CVE-2025-53630), more in
  [2026](https://openwall.com/lists/oss-security/2026/05/15/19)), and the chat template inside a GGUF can be changed
  to steer the model's answers -- while Hugging Face's page shows the template of a clean file
  ([Pillar Security, 2025](https://www.pillar.security/blog/llm-backdoors-at-the-inference-level-the-threat-of-poisoned-templates)).

What helps:

- Take models from their makers or from well-known quantizers with many downloads (e.g. unsloth, bartowski,
  ggml-org, lmstudio-community). Be wary of new accounts and of re-uploads of a known model under a new name
  ("fixed", "uncensored", "faster").
- Keep llama.cpp current: the parser bugs above are fixed in newer builds. A fresh install fetches the newest
  release; after that, update it now and then.
- ai-serve's downloader takes only `.gguf` files for which Hugging Face lists a sha256, and checks each download
  against it. That proves the file is the one in the repository -- not that the repository can be trusted.
- To check a GGUF's chat template: `curl -s localhost:<port>/props` on its llama-server shows the template it uses;
  compare it with the one in the original model's repository (`chat_template` in `tokenizer_config.json` or
  `chat_template.jinja`).
- Outside GGUF, prefer `.safetensors` over `.bin` / `.pt` / `.pkl` files.
- Run ai-serve as a normal user, not as root.

## Status

What has actually been run, as of this release (one NVIDIA Linux machine, one Apple Silicon MacBook). "Not tried"
means nobody has run it there yet -- not that it can't work:

| Part | Linux + NVIDIA | Mac (Apple Silicon) | Other |
|---|---|---|---|
| `./install.sh` on a clean copy, Gemma 4, chat with images | ✅ | ✅ Gemma 4 12B and E4B, chat with an image (M5 Pro, 24 GB) | AMD / Vulkan / CPU: not tried |
| Chatterbox (TTS), Whisper (STT) offers in `./ai-serve setup` | ✅ fresh clone, no Hugging Face token: both offers, then a German sentence spoken by Chatterbox (first call ~43 s with loading, then ~2 s) and transcribed by Whisper | Whisper ✅ (first call ~100 s, then ~1 s); Chatterbox (MLX) ✅ ~3 s for 5 s of speech (first load ~30 s), ✅ again from a fresh copy (23 s with loading, then 1 s) | not tried |
| Iris (ai-serve-sd) | ✅ clean setup, Vulkan build | ✅ 1024×1024 in ~24 s (first ~50 s), ~6.4 GB | not tried |
| ComfyUI (ai-serve-image): Z-Image, Qwen-Image-Edit, style transfer, MOSS | ✅ clean setup | ✅ fresh copy through the setup offer (~18.5 GB): Z-Image Turbo 1024×1024 in 51 s (76 s with loading), FLUX.2 [klein] edits in ~34 s, pictures from text ~12 s (but less reliable with fine structures such as spokes or rotor blades -- Z-Image stays the default), BiRefNet cut-out 9–12 s (M5 Pro; peak memory ~11.4 GB klein, ~13.4 GB Z-Image); Qwen-Image-Edit not in a Mac's setup offer (its fp8 text encoder doesn't run on Metal); MOSS as a GGUF (Q5) from *Downloads* ✅: turbo-4 at 1024×1024 in 26 s (71 s with loading), German text with umlauts right twice, `layout` kept the boxes (one misspelt word); peak ~11.4 GB, of it the 7.3 GB text encoder | not tried |
| Sound effects (ai-serve-image: Stable Audio 3) | ✅ through the gateway | ✅ 4 s of sound in 5 s, peak ~3.3 GB -- needs ComfyUI's `--fp32-vae`, which the plugin now sets on a Mac (bf16 gave only noise) | not tried |
| Video (ai-serve-image): LTX-2.5 text/picture → video with sound, Wan 2.2 picture → video, prompt writer | ✅ through the gateway (`/v1/video/jobs`, Playground); not on a clean setup | ✅ LTX-2.5 Q3, files by hand (`Lightricks/LTX-2.5` needs a Hugging Face account): 512×512, 4 s with sound in 267 s with ComfyUI's `--disable-smart-memory` (not one of the API's sizes yet); 768×768 took 14 min -- more than Metal's 16 GB limit on a 24 GB Mac, so it swapped | not tried |
| Faces in photos (ai-serve-vision: YuNet + AuraFace) | ✅ through the gateway, CUDA and CPU; ✅ fresh clone through the setup offer `vision-faces` (faces found in test photos) | ✅ fresh copy through the setup offer: 6 / 1 / 0 faces in the test photos, as on Linux | not tried |
| Downloads from the Playground / dashboard | ✅ ComfyUI model bundle; ✅ a Piper voice (TTS item) through the dashboard API, then spoken; STT/Iris items unit-tested only | ✅ a Piper voice (then spoken in 1 s); ComfyUI bundles for sound effects and MOSS | not tried |
| More machines (Tailscale) | ✅ | ✅ (as a device: Metal llama.cpp, model sent, chat through the coordinator) | Raspberry Pi, Android/Termux, WireGuard etc.: not tried |
| `./ai-serve plugin add <git-url>` | ✅ with [ai-serve-strata](https://github.com/geonom/ai-serve-strata) and [ai-serve-piper](https://github.com/geonom/ai-serve-piper) (cloned, manifest checked, setup.sh) | ✅ ai-serve-piper (cloned, set up, ready) | not tried |
| Plugins in repositories of their own (2026-12-03) | ✅ fresh clone: `plugin add` of ai-serve-tts, -stt, -image, -sd, -vision (cloned, manifest checked); ✅ `plugin adopt` of a bundled folder after a pull (code back, venv and models kept); install by a click: unit- and contract-tested | ✅ install by a click (ai-serve-vision: plan, confirm, models loaded); `plugin adopt` after a pull | not tried |
| Piper (CPU speech) through ai-serve-piper | ✅ fresh copy: plugin add, voice downloaded from the dashboard API, speech via `/v1/audio/speech` | ✅ through the setup offer, ~1 s per sentence | Raspberry Pi: not tried |
| Strata through the ai-serve-strata plugin | ✅ (two NVIDIA cards, 96 GB RAM) | not tried (made for dedicated GPUs; its VRAM/RAM split brings nothing on Apple Silicon) | not tried |

**Macs with 16 or 24 GB.** Measured on an M5 Pro with 24 GB (Metal llama.cpp): Gemma 4 12B uses 7.3 / 7.7 / 8.3 GB
at 8k / 16k / 32k context, ~22 tokens/s; E4B 4.3–4.9 GB, ~58 tokens/s – Gemma 4's sliding-window attention keeps the
context cheap. With 24 GB the setup suggests the 12B, Chatterbox, Whisper and Iris; with 16 GB E4B and Piper instead,
so the speech engine doesn't push the language model out of memory. A broken model download carries on where it
stopped, also in a new setup run.

Everything else listed in the docs (other TTS engines, diarization, OCR, the GPU manager …) runs daily on the
developer's NVIDIA machine, but not necessarily from a fresh install. Reports of what works elsewhere are welcome --
for a Mac, [docs/testing-on-a-mac.md](docs/testing-on-a-mac.md) lists the steps.

## Licenses

ai-serve itself: **AGPL-3.0** ([LICENSE](LICENSE)). The models have their own licenses, which the installer shows for
each offer (e.g. Gemma Terms of Use, Chatterbox MIT, Iris Apache-2.0). Some optional engines (e.g. OmniVoice) are not
licensed for commercial use.
