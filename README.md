# ai-serve

[![tests](https://github.com/geonom/ai-serve/actions/workflows/tests.yml/badge.svg)](https://github.com/geonom/ai-serve/actions/workflows/tests.yml)

A gateway for local AI on your own machine: language models (llama.cpp), text-to-speech, speech-to-text, image
generation, video (text or picture → video), sound effects and document reading – behind **one** OpenAI-compatible
API (`/v1/...`) plus a dashboard. Installed models are loaded when a request needs them (the plugin serving them is
started too) and unloaded after a while unused or when the memory is needed for something else. Apps such as the
Playground are started by you, or with ai-serve (Autostart).

<table>
<tr>
<td width="50%"><img src="docs/images/ui/dashboard-overview.webp" alt="The dashboard's overview: memory free on all graphics cards, the two models loaded and which card each one uses"><br><sub><b>Dashboard</b> -- what runs where: the models loaded right now and how much of each graphics card they use</sub></td>
<td width="50%"><img src="docs/images/ui/dashboard-compute.webp" alt="Compute and models: this machine with an RTX 3090 and an RTX 4060 Ti, a model working on each, and the list of models with what they can do"><br><sub><b>Compute &amp; models</b> -- every card and every model; a request loads its model on the card with room</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/ui/playground-chat.webp" alt="The Playground's chat: a request for a short note to customers and Gemma 4 12B's answer"><br><sub><b>Playground</b> (an app on the gateway) -- chat with any local model; it is loaded when the first message needs it</sub></td>
<td width="50%"><img src="docs/images/ui/playground-compare.webp" alt="Comparing image models: the same description drawn by Z-Image, MOSS and Iris side by side"><br><sub><b>Playground</b> -- the same description drawn by several image models side by side (Z-Image, MOSS, Iris)</sub></td>
</tr>
</table>

> **Alpha.** Developed and tested on Linux with NVIDIA GPUs; first runs on one Apple Silicon Mac. AMD, Vulkan-only and
> CPU-only machines are meant to work (the installer picks the matching llama.cpp build) but haven't been tried.
> Windows will come later. What exactly has been tried: [Status](#status).

> **A vibe coding project.** ai-serve was built largely through AI-assisted ("vibe") coding, for my own machines first.
> It has a sizeable test suite and the security-relevant parts were written test-first, but it has not been audited.
> **It comes without any warranty or responsibility for functionality or security** – use it at your own risk
> (see sections 15 and 16 of the [license](LICENSE)).

## Install

**On a Mac, without a terminal:** a disk image with the app ai-serve, from the first release after v0.2.0-alpha on
the [release page](https://github.com/geonom/ai-serve/releases) -- `ai-serve-arm64.dmg`, for Macs with Apple Silicon
only (an Intel Mac has neither the GPU memory nor MLX for the offers; there is no image for it).

1. Open the image and drag ai-serve onto Applications.
2. Open it. The first time, macOS says it can't check the app: it isn't signed with an Apple Developer ID. Click
   "Done" in that message with the mouse -- don't press Enter, the blue default button is "Move to Bin". Go to
   System Settings → Privacy & Security, scroll down, click "Open Anyway" (on a German Mac „Dennoch öffnen“) next to
   "ai-serve.app was blocked"; macOS asks once more ("Open ai-serve.app?"): "Open Anyway" again, then Touch ID or
   the password. Opened straight from the disk image, ai-serve offers to move itself to Applications.
3. The setup page opens in the browser: the same choices as `./install.sh` below. A small icon in the menu bar says
   that ai-serve is being set up and opens the page again if its tab was closed. Afterwards, opening ai-serve opens
   its dashboard, and the icon shows whether ai-serve runs and what it is doing, and starts or stops it.

**One ai-serve at a time:** a second installation on the same Mac (or Linux user) doesn't start while another runs;
the app (or `./ai-serve start`) names it and offers to stop it. For development, `AI_SERVE_MULTI=1` lets both run.

**Updating:** open the new version's disk image and its app. While an older ai-serve runs, the new one asks to
replace it (the old one is stopped with its apps and models), moves itself to Applications and says when it is
done; models and settings stay.

Everything lives in `~/Library/Application Support/ai-serve` (log: `logs/app.log` there), also what the plugins
download from Hugging Face or for torch (`cache/` there) -- deleting that folder removes all of it. Plugins are fetched with
git: when macOS offers the "command line developer tools", say yes. Run on one Apple Silicon Mac (24 GB, macOS 26)
from v0.3.0-alpha.2 to alpha.5: setup, menu bar icon, pausing and quitting, opening it again, an update over an
older version. Not tried yet: the offer to move itself to Applications.

**With a terminal** (Linux, or a Mac): requirements `git` and [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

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
| Whisper (WhisperX: large-v3-turbo with NVIDIA, else medium) | Speech-to-text; telling speakers apart with pyannote needs a free Hugging Face token (below) | 2–8 GB |
| Iris-3B Turbo | Images from text descriptions (stable-diffusion.cpp) | 5.5 GB |
| ComfyUI ([ai-serve-image](https://github.com/geonom/ai-serve-image)) | Pictures from text (Z-Image Turbo, FLUX.2 [klein]), editing and style transfer (Qwen-Image-Edit 2511); MOSS-Image (text in pictures) as a later download. With 8–12 GB on the GPU and on a Mac only Z-Image + klein | ~35 GB (8–12 GB GPU, Mac: ~18.5 GB) |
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
that ai-serve starts when it's needed. Each one has a repository of its own. The examples were made with them,
for Kernweiß, a made-up vegan cheesecake bakery; prompts and times are in each plugin's README:

| Plugin | What it does | Example |
|---|---|---|
| [ai-serve-tts](https://github.com/geonom/ai-serve-tts) | Speech output with voice cloning (CosyVoice 3, Chatterbox, OmniVoice, Qwen3-TTS, VoxCPM2) | [Chatterbox, below](#examples) |
| [ai-serve-piper](https://github.com/geonom/ai-serve-piper) | Fast speech output on the CPU (Piper) -- also a template for your own plugin, MIT | [Piper, below](#examples) |
| [ai-serve-stt](https://github.com/geonom/ai-serve-stt) | Transcription (WhisperX with speakers, Nemotron, MOSS-Transcribe) | [Ten German sentences, four Whisper sizes compared](https://github.com/geonom/ai-serve-stt#install-in-ai-serve) |
| [ai-serve-image](https://github.com/geonom/ai-serve-image) | Images, video and music through ComfyUI | <img src="https://raw.githubusercontent.com/geonom/ai-serve-image/main/docs/examples/moss.webp" width="140" alt="A delivery van lettered KERNWEISS – Vegane Käsekuchen, made with MOSS-Image"><br>[video, song, sound: below](#examples) |
| [ai-serve-sd](https://github.com/geonom/ai-serve-sd) | Images with Iris (stable-diffusion.cpp), small and quick | <img src="https://raw.githubusercontent.com/geonom/ai-serve-sd/main/docs/examples/iris.webp" width="140" alt="A lemon and poppy seed cheesecake as a watercolour, made with Iris"> |
| [ai-serve-vision](https://github.com/geonom/ai-serve-vision) | Faces and objects in photos (`/v1/vision/analyze`) | |
| [ai-serve-strata](https://github.com/geonom/ai-serve-strata) | Strata: large mixture-of-experts models whose experts partly stay in RAM -- e.g. Qwen3.8-Flash-Next (125B) across all GPUs or Qwen4-35B-A3B on one card -- for PCs with a graphics card and lots of RAM ([docs/strata.md](docs/strata.md)) | |
| [ai-serve-benchmark](https://github.com/geonom/ai-serve-benchmark) | Which of your models can do what: everyday tasks for Kernweiß, scored exactly, with how often, how fast and how badly a model fails (early alpha) | [Results of the quick test](https://github.com/geonom/ai-serve-benchmark#status) |

### Examples

**Speech, Chatterbox** ([ai-serve-tts](https://github.com/geonom/ai-serve-tts)), a synthetic German voice (designed,
never recorded): *"Guten Morgen, hier ist Kernweiß! Heute frisch aus dem Ofen: Zitrone-Mohn und Blaubeere."*

https://github.com/user-attachments/assets/651fc35c-8e89-43d4-a753-316531feed2b

**Speech, Piper** ([ai-serve-piper](https://github.com/geonom/ai-serve-piper)), the voice Thorsten (German, CC0) --
the same sentence, in 2.1 s on the CPU:

https://github.com/user-attachments/assets/e8326cde-d4c7-4127-aa84-48006352c772

**Video with sound, LTX-2.5** ([ai-serve-image](https://github.com/geonom/ai-serve-image)), 8 s at 1280×704 from one
paragraph, made in 112 s on an RTX 3090 (int8, Lightricks' text encoder, seed 41): *a cheerful young baker opens the
oven of a small, warm bakery in the early morning, lifts out a golden lemon and poppy seed cheesecake, turns to the
camera with a proud smile and says in German: "Frisch aus dem Ofen: Zitrone-Mohn!" The camera slowly pushes in. Sound:
the oven door clunks, a tray slides, quiet bakery ambience* (shortened; the whole lemon beside the cake is the model's
own idea):

https://github.com/user-attachments/assets/d8ba0454-d193-4ed5-9db7-c4181fb1372e

**Sound effect, Stable Audio 3** ([ai-serve-image](https://github.com/geonom/ai-serve-image)): *a heavy industrial
bakery oven door opens with a clunk, a tray slides out, the door shuts*:

https://github.com/user-attachments/assets/b1a71566-3754-4dc8-8884-ef2301c47c5f

**A song, ACE-Step 1.5 Turbo** ([ai-serve-image](https://github.com/geonom/ai-serve-image)): "Cheesecake for
Christmas", 2:30 made in 47 s -- an excerpt:

https://github.com/user-attachments/assets/9daff1e4-a585-49ad-9eb8-20f8b91ffad0

Install one from the dashboard (*Apps & Services → Plugins*: you see what its setup will do before it runs), from
the Playground page that needs it, or at the terminal -- any other plugin too, by its git URL:

```bash
./ai-serve plugin add https://github.com/<someone>/<plugin>
./ai-serve plugin list
```

A plugin is someone else's code: its manifest is checked, and nothing of it runs before you confirm. Once it runs, it
can reach everything your account can (files, tokens, the network) -- look at its repository first, or have an
assistant such as Claude review it. Models a
plugin offers but that aren't installed yet can be downloaded from the Playground or the dashboard (*Compute & models
→ Downloads*). Installed before 2026-12-03, when the plugins still came
bundled under `plugins/`? After `git pull` their code is gone but their environments and models are still there --
`./ai-serve plugin adopt --all` turns each of those folders into a clone of its repository and keeps everything else
(`./ai-serve start` reminds you).

Existing OpenAI-compatible model servers such as **Ollama** or **LM Studio** can be added in the dashboard
(*Compute & models → More model servers*), on custom ports too. The other way round, the Playground can talk to such a
server directly. Both were tried with a plain llama-server standing in – not yet with Ollama or LM Studio themselves. Writing a plugin: [docs/plugins.md](docs/plugins.md),
[docs/service-manifest.md](docs/service-manifest.md). API: [docs/API.md](docs/API.md).

## More machines

Other machines of yours – a MacBook, a second PC, a Raspberry Pi – can run models too: a request this machine can't
serve goes to one that has the model and room for it, which computes the answer (a model is not split across
machines). They need a private
network between them: [Tailscale](https://tailscale.com) is what has been tested (a free personal account is enough),
WireGuard, Headscale, NetBird, ZeroTier or Nebula are meant to work too but haven't been tried. With Tailscale:
install it on both machines with the same account, set `NETWORK_PROVIDER=tailscale` in `ai-serve.local.env`, then
*Compute & models → Add a machine* gives a one-time command for the new device. Step by step, and the other networks:
[docs/devices.md](docs/devices.md). Tried with a Linux PC and a MacBook; Raspberry Pi and Android not yet.

## Security

By default only this machine can use the dashboard and the API. Other devices on your local network need a key
(`LLAMA_SERVE_API_KEY`, at least 32 characters, in `ai-serve.local.env`); a private overlay network (Tailscale,
WireGuard …) can be configured. "This machine" means your user account (and root): another account on the same
computer needs the key too (checked on Linux and macOS). Nothing is exposed to the internet unless you set that up explicitly. ai-serve starts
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

| Part | Linux + NVIDIA | Mac (Apple Silicon) | Other | Details |
|---|---|---|---|---|
| `./install.sh` on a clean copy, Gemma 4, chat with images | ✅ | ✅ | not tried | [Mac](docs/testing-on-a-mac.md#measured-so-far-m5-pro-24-gb) |
| Chatterbox, other TTS engines | ✅ | ✅ Chatterbox (MLX) | not tried | [ai-serve-tts](https://github.com/geonom/ai-serve-tts#status) |
| Whisper and other STT engines | ✅ | ✅ Whisper | not tried | [ai-serve-stt](https://github.com/geonom/ai-serve-stt#status) |
| Piper | ✅ | ✅ | not tried | [ai-serve-piper](https://github.com/geonom/ai-serve-piper#status) |
| Iris | ✅ | ✅ | not tried | [ai-serve-sd](https://github.com/geonom/ai-serve-sd#status) |
| ComfyUI: pictures, sound effects, video | ✅ | ✅ except Qwen-Image-Edit | not tried | [ai-serve-image](https://github.com/geonom/ai-serve-image#status) |
| Faces in photos | ✅ | ✅ | not tried | [ai-serve-vision](https://github.com/geonom/ai-serve-vision#status) |
| Downloads from the Playground / dashboard | ✅ ComfyUI, Piper (STT and Iris items unit-tested only) | ✅ ComfyUI, Piper | not tried | |
| Plugins: `plugin add`, install by a click, `plugin adopt` | ✅ (install by a click unit-tested only) | ✅ | not tried | |
| More machines (Tailscale) | ✅ | ✅ as a device | not tried | [docs/devices.md](docs/devices.md) |
| Mac app from the disk image (setup page, dashboard, menu bar icon) | – | ✅ (one Mac; moving itself to Applications not tried) | – | |
| Strata | ✅ | not tried | not tried | [ai-serve-strata](https://github.com/geonom/ai-serve-strata) |
| Benchmark | ✅ run by hand (install by a click unit-tested only) | not tried | not tried | [ai-serve-benchmark](https://github.com/geonom/ai-serve-benchmark#status) |

"Other" means AMD, Vulkan-only, CPU-only, a Raspberry Pi, Android or networks other than Tailscale.

**Macs with 16 or 24 GB.** With 24 GB the setup suggests Gemma 4 12B (7.3–8.3 GB up to 32k context), Chatterbox,
Whisper and Iris; with 16 GB E4B and Piper instead, so the speech engine doesn't push the language model out of
memory.

Everything else listed in the docs (other TTS engines, diarization, OCR, the GPU manager …) runs daily on the
developer's NVIDIA machine, but not necessarily from a fresh install. Reports of what works elsewhere are welcome.

## Licenses

ai-serve itself: **AGPL-3.0** ([LICENSE](LICENSE)). The models have their own licenses, which the installer shows for
each offer (e.g. Gemma Terms of Use, Chatterbox MIT, Iris Apache-2.0). Some optional engines (e.g. OmniVoice) are not
licensed for commercial use.
