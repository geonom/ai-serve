# Installing, updating, adding plugins

The short version is in the [README](../README.md#try-it). This page has the details: both ways to install, what
the installer offers, updating, plugins and other model servers.

## On a Mac, without a terminal

A disk image with the app ai-serve, from the first release after v0.2.0-alpha on the
[release page](https://github.com/geonom/ai-serve/releases) -- `ai-serve-arm64.dmg`, for Macs with Apple Silicon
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

**Updating:** open the new version's disk image and its app. While an older ai-serve runs, the new one asks to
replace it (the old one is stopped with its apps and models), moves itself to Applications and says when it is
done; models and settings stay.

Everything lives in `~/Library/Application Support/ai-serve` (log: `logs/app.log` there), also what the plugins
download from Hugging Face or for torch (`cache/` there) -- deleting that folder removes all of it. Plugins are
fetched with git: when macOS offers the "command line developer tools", say yes. Run on one Apple Silicon Mac
(24 GB, macOS 26) from v0.3.0-alpha.2 to alpha.5: setup, menu bar icon, pausing and quitting, opening it again, an
update over an older version; v0.3.0-alpha.11 ran there too (2026-12-10). Not tried yet: the offer to move itself to Applications.

## With a terminal (Linux, or a Mac)

Requirements: `git` and [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/geonom/ai-serve.git && cd ai-serve
./install.sh
```

Then: `./ai-serve start` → <http://localhost:8030> (another port: `AI_SERVE_PORT=8031 ./ai-serve start`; in the
background: `./ai-serve start -d`; also `./ai-serve stop`, `restart`, `status`). The **Playground** (under *Apps &
Services*) lets you try everything the gateway offers. The dashboard and the Playground are in English, with a
switch to German at the top right.

**One ai-serve at a time:** a second installation on the same Mac (or Linux user) doesn't start while another runs;
the app (or `./ai-serve start`) names it and offers to stop it. For development, `AI_SERVE_MULTI=1` lets both run.

## What the installer offers

The installer fetches the right llama.cpp build for this machine and offers a basic set of services – all optional.
It looks at the GPU memory (on a Mac: the part of the RAM the GPU may use), the RAM and the free disk space and
suggests what fits; the suggestions are the defaults when it asks. `./ai-serve offers` shows them with the reasons,
`./install.sh --recommended --yes` takes them without asking.

**Without a graphics card** (or to keep it small): `./ai-serve setup --profile cpu --yes`, or *CPU only (minimal)*
on the setup page, picks the same small set on every machine – Gemma 4 E2B, Piper, Whisper and text recognition
(ai-serve-ocr). Measured on a 6-core Ryzen 5 5600X without its GPU: E2B answers ~26 tokens per second, Piper speaks
a sentence in about half a second, Whisper medium transcribes ~3x faster than real time, text recognition reads a
page in about half a second. Images, image editing and cloned voices need a graphics card (or a Mac).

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

**Macs with 16 or 24 GB.** With 24 GB the setup suggests Gemma 4 12B (7.3–8.3 GB up to 32k context), Chatterbox,
Whisper and Iris; with 16 GB E4B and Piper instead, so the speech engine doesn't push the language model out of
memory.

**Telling speakers apart:** with Whisper it uses pyannote's model, which is gated on Hugging Face – you need an
account there, and then accept its terms on <https://huggingface.co/pyannote/speaker-diarization-community-1> and put
`HF_TOKEN=<your token>` into `ai-serve.local.env`; recognising the same speaker across recordings uses it too. On an
NVIDIA GPU, MOSS-Transcribe (`engine: "moss"`) and Nemotron diarization – both downloadable from *Downloads* – need
no token. Transcription itself works without having an account and without having to accept its terms.

## More models

A GGUF language model from Hugging Face: *Compute & models → Language model from Hugging Face*, or
`./ai-serve model add https://huggingface.co/<owner>/<repo>-GGUF` (whose files to trust: [Where models come
from](security.md#where-models-come-from)). Language models, embeddings, voices, Whisper sizes, TTS engines, image
models: what it takes for each kind, in [models.md](models.md). Models a plugin offers but that aren't installed yet
can be downloaded from the Playground or the dashboard (*Compute & models → Downloads*).

Which llama.cpp version runs which model, and switching between versions: [UPDATE_LLAMA_CPP.md](UPDATE_LLAMA_CPP.md).

## Plugins

Everything except llama.cpp is a **plugin**: a separate program with a small manifest (`llama-serve.service.json`)
that ai-serve starts when it's needed. Each one has a repository of its own (listed in the
[README](../README.md#plugins)).

Install one from the dashboard (*Apps & Services → Plugins*: you see what its setup will do before it runs), from
the Playground page that needs it, or at the terminal -- any other plugin too, by its git URL:

```bash
./ai-serve plugin add https://github.com/<someone>/<plugin>
./ai-serve plugin list
```

A plugin is someone else's code: its manifest is checked, and nothing of it runs before you confirm. Once it runs, it
can reach everything your account can (files, tokens, the network) -- look at its repository first, or have an
assistant such as Claude review it.

Installed before 2026-12-03, when the plugins still came bundled under `plugins/`? After `git pull` their code is
gone but their environments and models are still there -- `./ai-serve plugin adopt --all` turns each of those
folders into a clone of its repository and keeps everything else (`./ai-serve start` reminds you).

Writing a plugin: [plugins.md](plugins.md), [service-manifest.md](service-manifest.md).

## Other model servers

Existing OpenAI-compatible model servers such as **Ollama** or **LM Studio** can be added in the dashboard
(*Compute & models → More model servers*), on custom ports too. The other way round, the Playground can talk to such a
server directly. Both were tried with a plain llama-server standing in – not yet with Ollama or LM Studio themselves.

## More machines

Other machines of yours can run models too: [devices.md](devices.md).
